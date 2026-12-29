#!/usr/bin/env python3
"""Interactive 3D Web Viewer for LunArmBench × NASA JSC iMETRO powered by Viser + MuJoCo 4.2.0.

Runs real MuJoCo 4.2.0 physics on CPU (works on headless cloud VMs with zero GPU) and streams
live 3D body transforms to a hardware-accelerated Three.js WebGL viewport in any browser.

Usage:
    python3 scripts/viser_live.py --port 8080
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import trimesh
import viser

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from lunarmbench.controllers import build_versor_scenarios, get_policy
from lunarmbench.judge import evaluate_trace
from lunarmbench.physics_env import EpisodeConfig, IMetroConnectorEnv

MOVING_BODY_NAMES = {
    "vention_rail_carriage",
    "ewellix_lift_higher_link",
    "ewellix_lift_middle_link",
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
    "finger_1_link",
    "finger_2_link",
    "connector_plug",
}


def _geom_rgba(model: mujoco.MjModel, geom_id: int) -> np.ndarray:
    mat_id = int(model.geom_matid[geom_id])
    if mat_id >= 0:
        rgba = model.mat_rgba[mat_id].copy()
    else:
        rgba = model.geom_rgba[geom_id].copy()
    if rgba[3] <= 0.01:
        rgba[3] = 1.0
    return np.clip(rgba, 0.0, 1.0)


def _geom_to_trimesh(model: mujoco.MjModel, geom_id: int) -> Optional[trimesh.Trimesh]:
    """Convert a MuJoCo geom in its parent body's local frame to a colored trimesh.Trimesh."""
    gtype = int(model.geom_type[geom_id])
    size = model.geom_size[geom_id]
    mesh: Optional[trimesh.Trimesh] = None

    if gtype == mujoco.mjtGeom.mjGEOM_MESH:
        mid = int(model.geom_dataid[geom_id])
        v_adr = int(model.mesh_vertadr[mid])
        v_num = int(model.mesh_vertnum[mid])
        f_adr = int(model.mesh_faceadr[mid])
        f_num = int(model.mesh_facenum[mid])
        if v_num == 0 or f_num == 0:
            return None
        verts = model.mesh_vert[v_adr : v_adr + v_num].copy()
        faces = model.mesh_face[f_adr : f_adr + f_num].copy()
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=(2.0 * size[0], 2.0 * size[1], 2.0 * size[2]))
    elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(radius=float(size[0]), height=2.0 * float(size[1]), sections=24)
    elif gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(height=2.0 * float(size[1]), radius=float(size[0]), count=[12, 12])
    elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=float(size[0]))
    else:
        return None

    # Apply geom local pose (pos + quat wxyz) relative to parent body
    pos = model.geom_pos[geom_id]
    quat = model.geom_quat[geom_id]
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, quat)
    T = np.eye(4)
    T[:3, :3] = R.reshape(3, 3)
    T[:3, 3] = pos
    mesh.apply_transform(T)

    rgba_u8 = (np.clip(_geom_rgba(model, geom_id), 0.0, 1.0) * 255).astype(np.uint8)
    face_colors = np.tile(rgba_u8, (len(mesh.faces), 1))
    mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, face_colors=face_colors)
    return mesh


def _merge_meshes(meshes: List[trimesh.Trimesh]) -> Optional[trimesh.Trimesh]:
    if not meshes:
        return None
    if len(meshes) == 1:
        return meshes[0]
    return trimesh.util.concatenate(meshes)


def _led_rgb_from_state(st: Dict[str, Any]) -> Tuple[int, int, int]:
    if st["overload"]:
        return (242, 42, 42)
    if st["latch_engaged"] and st["continuity_ok"]:
        return (26, 235, 108)
    if st["latch_engaged"] and not st["upstream_supply_ok"]:
        return (242, 64, 64)
    if st["in_pin_contact"]:
        return (250, 184, 30)
    return (82, 96, 114)


def main() -> None:
    parser = argparse.ArgumentParser(description="Viser interactive 3D web viewer for LunArmBench.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP/WS port (default: 8080)")
    args = parser.parse_args()

    scenarios_list = build_versor_scenarios()
    scenarios = {c.scenario_id: c for c in scenarios_list}
    scenario_ids = [c.scenario_id for c in scenarios_list]

    print(f"[Viser] Building NASA JSC iMETRO + LunArmBench visual geometry...")
    # Build once with passive_guide=True so we have the guide mesh ready to toggle instantaneously
    ref_cfg = replace(scenarios["S2_deceptive_near_seat"], use_passive_guide=True)
    ref_env = IMetroConnectorEnv(ref_cfg)
    ref_env.reset()
    m, d = ref_env.model, ref_env.data

    server = viser.ViserServer(host=args.host, port=args.port, label="LunArmBench × NASA iMETRO")
    server.scene.set_up_direction("+z")
    server.scene.add_grid(
        "/floor_grid",
        width=6.0,
        height=6.0,
        cell_size=0.25,
        cell_thickness=1.0,
        cell_color=(52, 66, 90),
        section_size=1.0,
        section_color=(82, 104, 138),
        position=(0.2, 0.6, 0.0),
    )

    # Extract visual meshes grouped by body (separating passive guide & witness LED)
    body_meshes: Dict[int, List[trimesh.Trimesh]] = {}
    guide_meshes: List[trimesh.Trimesh] = []
    led_world_pos = np.array([0.324, 1.078, 1.156])

    for g in range(m.ngeom):
        if int(m.geom_group[g]) == 3:  # collision-only
            continue
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if gname == "floor_plane":
            continue
        if gname == "fixture_status_led":
            led_world_pos = d.geom_xpos[g].copy()
            continue
        tm = _geom_to_trimesh(m, g)
        if tm is None:
            continue
        if gname.startswith("passive_guide_petal_"):
            # Transform petal into world coordinates directly
            b_id = int(m.geom_bodyid[g])
            T_b = np.eye(4)
            T_b[:3, :3] = d.xmat[b_id].reshape(3, 3)
            T_b[:3, 3] = d.xpos[b_id]
            tm.apply_transform(T_b)
            guide_meshes.append(tm)
        else:
            b_id = int(m.geom_bodyid[g])
            body_meshes.setdefault(b_id, []).append(tm)

    # Register static & moving body meshes in Viser scene
    moving_handles: Dict[str, viser.SceneNodeHandle] = {}
    static_meshes_world: List[trimesh.Trimesh] = []

    for b_id, mlist in body_meshes.items():
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b_id) or f"body_{b_id}"
        merged = _merge_meshes(mlist)
        if merged is None:
            continue
        if bname in MOVING_BODY_NAMES:
            handle = server.scene.add_mesh_trimesh(
                f"/bodies/{bname}",
                mesh=merged,
                position=tuple(float(v) for v in d.xpos[b_id]),
                wxyz=tuple(float(v) for v in d.xquat[b_id]),
            )
            moving_handles[bname] = handle
        else:
            T_b = np.eye(4)
            T_b[:3, :3] = d.xmat[b_id].reshape(3, 3)
            T_b[:3, 3] = d.xpos[b_id]
            merged.apply_transform(T_b)
            static_meshes_world.append(merged)

    static_merged = _merge_meshes(static_meshes_world)
    if static_merged is not None:
        server.scene.add_mesh_trimesh("/imetro_static_scene", mesh=static_merged)

    guide_merged = _merge_meshes(guide_meshes)
    guide_handle = None
    if guide_merged is not None:
        guide_handle = server.scene.add_mesh_trimesh(
            "/passive_guide_collar",
            mesh=guide_merged,
            visible=False,
        )

    led_handle = server.scene.add_icosphere(
        "/fixture_witness_led",
        radius=0.015,
        color=(82, 96, 114),
        position=tuple(float(v) for v in led_world_pos),
    )

    # Set crisp default camera when any browser client connects
    def _set_camera_closeup(client: viser.ClientHandle) -> None:
        client.camera.position = (-0.22, 0.50, 1.24)
        client.camera.look_at = (0.28, 0.94, 1.09)
        client.camera.up_direction = (0.0, 0.0, 1.0)

    def _set_camera_overview(client: viser.ClientHandle) -> None:
        client.camera.position = (-1.15, -0.50, 1.78)
        client.camera.look_at = (0.28, 0.72, 1.12)
        client.camera.up_direction = (0.0, 0.0, 1.0)

    @server.on_client_connect
    def _on_connect(client: viser.ClientHandle) -> None:
        _set_camera_closeup(client)

    # --- Shared Simulation State & Thread Control ---
    state_lock = threading.Lock()
    stop_event = threading.Event()
    sim_thread: Dict[str, Optional[threading.Thread]] = {"t": None}

    # --- GUI Controls ---
    with server.gui.add_folder("LunArmBench × NASA iMETRO", expand_by_default=True):
        dd_scenario = server.gui.add_dropdown(
            "Scenario Preset",
            options=scenario_ids,
            initial_value="S2_deceptive_near_seat",
        )
        btn_run = server.gui.add_button("▶ Run Episode in MuJoCo", color="green")
        btn_stop = server.gui.add_button("■ Stop / Reset", color="gray")
        sl_speed = server.gui.add_slider("Playback Speed", min=0.25, max=2.5, step=0.25, initial_value=1.0)

    with server.gui.add_folder("Perturbation & Hardware Overrides", expand_by_default=True):
        dd_policy = server.gui.add_dropdown(
            "Policy",
            options=["naive_pose_v0", "force_guarded_recovery_v1"],
            initial_value="naive_pose_v0",
        )
        sl_off_x = server.gui.add_slider("Offset X (mm)", min=-14.0, max=14.0, step=0.5, initial_value=0.0)
        sl_off_z = server.gui.add_slider("Offset Z (mm)", min=-14.0, max=14.0, step=0.5, initial_value=0.0)
        sl_mu = server.gui.add_slider("Friction (μ)", min=0.10, max=0.45, step=0.02, initial_value=0.28)
        dd_grav = server.gui.add_dropdown("Gravity", options=["lunar_surface", "earth_reference"], initial_value="lunar_surface")
        cb_guide = server.gui.add_checkbox("Passive Alignment Guide Collar", initial_value=False)
        cb_supply_fault = server.gui.add_checkbox("Inject Upstream Supply Fault", initial_value=False)

    with server.gui.add_folder("Camera Presets", expand_by_default=False):
        btn_cam_cu = server.gui.add_button("Close-Up (Fixture & Gripper)")
        btn_cam_ov = server.gui.add_button("Overview (Full ChonkUR L. Rail-E)")

    with server.gui.add_folder("Live Telemetry & Independent Judge", expand_by_default=True):
        md_status = server.gui.add_markdown(
            "**Ready.** Select a scenario (default: `S2_deceptive_near_seat`) and click **▶ Run Episode in MuJoCo**.\n\n"
            "Drag to orbit · Scroll to zoom · Right-drag to pan."
        )

    def _sync_scene_from_env(env: IMetroConnectorEnv, truth: Dict[str, Any]) -> None:
        m_e, d_e = env.model, env.data
        led_rgb = _led_rgb_from_state(truth)
        with server.atomic():
            for bname, handle in moving_handles.items():
                bid = mujoco.mj_name2id(m_e, mujoco.mjtObj.mjOBJ_BODY, bname)
                if bid >= 0:
                    handle.position = tuple(float(v) for v in d_e.xpos[bid])
                    handle.wxyz = tuple(float(v) for v in d_e.xquat[bid])
            if guide_handle is not None:
                guide_handle.visible = bool(env.config.use_passive_guide)
            led_handle.color = led_rgb

    def _build_current_config() -> EpisodeConfig:
        base = scenarios[dd_scenario.value]
        return replace(
            base,
            policy_name=dd_policy.value,
            lateral_offset_mm=(float(sl_off_x.value), float(sl_off_z.value)),
            contact_friction_mu=float(sl_mu.value),
            gravity_profile=dd_grav.value,
            use_passive_guide=bool(cb_guide.value),
            upstream_supply_ok=not bool(cb_supply_fault.value),
            policy_can_read_load_telemetry=bool(cb_supply_fault.value) or base.policy_can_read_load_telemetry,
        )

    def _apply_preset_to_gui() -> None:
        cfg = scenarios[dd_scenario.value]
        dd_policy.value = cfg.policy_name
        sl_off_x.value = float(cfg.lateral_offset_mm[0])
        sl_off_z.value = float(cfg.lateral_offset_mm[1])
        sl_mu.value = float(cfg.contact_friction_mu)
        dd_grav.value = cfg.gravity_profile
        cb_guide.value = bool(cfg.use_passive_guide)
        cb_supply_fault.value = not bool(cfg.upstream_supply_ok)
        if guide_handle is not None:
            guide_handle.visible = bool(cfg.use_passive_guide)

    @dd_scenario.on_update
    def _(_) -> None:
        _apply_preset_to_gui()

    @cb_guide.on_update
    def _(_) -> None:
        if guide_handle is not None:
            guide_handle.visible = bool(cb_guide.value)

    @btn_cam_cu.on_click
    def _(_) -> None:
        for client in server.get_clients().values():
            _set_camera_closeup(client)

    @btn_cam_ov.on_click
    def _(_) -> None:
        for client in server.get_clients().values():
            _set_camera_overview(client)

    def _stop_running() -> None:
        stop_event.set()
        t = sim_thread.get("t")
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        stop_event.clear()

    @btn_stop.on_click
    def _(_) -> None:
        _stop_running()
        cfg = _build_current_config()
        env = IMetroConnectorEnv(cfg)
        env.reset()
        _sync_scene_from_env(env, env.get_independent_fixture_state())
        md_status.content = f"**Reset** to `{cfg.scenario_id}` standoff. Click **▶ Run Episode in MuJoCo**."

    def _run_episode_worker() -> None:
        with state_lock:
            cfg = _build_current_config()
            md_status.content = f"**Running** `{cfg.scenario_id}` (`{cfg.policy_name}`) in MuJoCo 4.2.0..."
            env = IMetroConnectorEnv(cfg)
            policy = get_policy(cfg.policy_name)

            dt = env.scene_opts.timestep
            render_every = 15  # ~33 Hz WebSocket pose stream
            step_i = 0
            t_wall0 = time.perf_counter()

            def _cb(e: IMetroConnectorEnv, obs: Dict[str, Any], truth: Dict[str, Any], phase: str, decl: str) -> None:
                nonlocal step_i
                step_i += 1
                if stop_event.is_set():
                    raise InterruptedError("Stopped by user")
                if step_i == 1 or (step_i % render_every == 0):
                    _sync_scene_from_env(e, truth)
                    if step_i % (render_every * 2) == 0 or step_i == 1:
                        latch_s = "LOCKED" if truth["latch_engaged"] else ("OPEN/FREE" if not truth["grasp_active"] else "UNLATCHED")
                        md_status.content = (
                            f"**Phase:** `{phase.upper()}` · `t = {truth['t_s']:.2f} s`\n\n"
                            f"| Metric | Live Value |\n|---|---|\n"
                            f"| True Depth | `{truth['depth_mm']:.1f} mm` (latch ≥ 98) |\n"
                            f"| Wrist Force | `{truth['wrist_force_mag_n']:.1f} N` (limit 45 N) |\n"
                            f"| Latch / Grasp | `{latch_s}` (clear `{truth['gripper_clearance_mm']:.0f} mm`) |\n"
                            f"| Independent Load | `{truth['load_power_w']:.1f} W` |\n"
                            f"| Policy Claim | `{decl}` |"
                        )
                    target_wall = (step_i * dt) / max(0.1, float(sl_speed.value))
                    sleep_s = target_wall - (time.perf_counter() - t_wall0)
                    if sleep_s > 0:
                        time.sleep(min(sleep_s, 0.05))

            try:
                pol_summary = policy.run(env, frame_cb=_cb)
            except InterruptedError:
                return

            truth_final = env.get_independent_fixture_state()
            _sync_scene_from_env(env, truth_final)
            manifest = env.build_episode_manifest(pol_summary)
            verdict = evaluate_trace(manifest, env.telemetry, pol_summary)
            m_v = verdict["metrics"]

            naive_tag = verdict["naive_judge_verdict"] + (" **(FALSE POS!)**" if verdict["naive_false_positive"] else "")
            ev_lines = "\n".join(f"- {e}" for e in verdict["contributing_evidence"])
            pkt_md = ""
            if verdict["operator_evidence_packet"]:
                pkt_md = "\n\n**Operator Evidence Packet:**\n```json\n" + json.dumps(verdict["operator_evidence_packet"], indent=2) + "\n```"

            md_status.content = (
                f"### Verdict: `{verdict['lunarmbench_verdict']}`\n"
                f"- **Policy Claim:** `{pol_summary['declared_outcome']}`\n"
                f"- **Naive Judge:** `{naive_tag}`\n"
                f"- **Depth:** `{m_v['max_depth_mm']:.1f} mm → {m_v['final_depth_mm']:.1f} mm` (back-out `{m_v['post_release_backout_mm']:.1f} mm`)\n"
                f"- **Peak Force:** `{m_v['peak_force_n']:.1f} N` · **Final Load:** `{m_v['final_load_power_w']:.1f} W`\n\n"
                f"**Evidence:**\n{ev_lines}{pkt_md}"
            )

    @btn_run.on_click
    def _(_) -> None:
        _stop_running()
        t = threading.Thread(target=_run_episode_worker, daemon=True)
        sim_thread["t"] = t
        t.start()

    # Sync initial pose cleanly
    _apply_preset_to_gui()
    _sync_scene_from_env(ref_env, ref_env.get_independent_fixture_state())
    print(f"[Viser] Live 3D MuJoCo server ready on http://{args.host}:{args.port}")

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
