#!/usr/bin/env python3
"""Interactive 3D MuJoCo live viewer for LunArmBench × NASA JSC iMETRO.

Run on macOS (Apple Silicon / Intel) with `mjpython` (installed with the `mujoco` pip package):
    mjpython scripts/view_live.py --scenario S2_deceptive_near_seat
    mjpython scripts/view_live.py --scenario S3b_misalign_force_guarded_recovery
    mjpython scripts/view_live.py --scenario S3c_misalign_passive_guide_comparator

Run on Linux desktop with:
    python3 scripts/view_live.py --scenario S2_deceptive_near_seat
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import mujoco
import mujoco.viewer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from lunarmbench.controllers import build_versor_scenarios, get_policy
from lunarmbench.judge import evaluate_trace
from lunarmbench.physics_env import IMetroConnectorEnv


def main() -> None:
    scenarios = {c.scenario_id: c for c in build_versor_scenarios()}

    parser = argparse.ArgumentParser(description="Launch live interactive 3D MuJoCo viewer for LunArmBench.")
    parser.add_argument(
        "--scenario",
        default="S2_deceptive_near_seat",
        choices=list(scenarios.keys()),
        help="Scenario to run interactively (default: S2_deceptive_near_seat).",
    )
    parser.add_argument("--list", action="store_true", help="List available scenarios and exit.")
    parser.add_argument("--speed", type=float, default=1.0, help="Real-time playback multiplier (default: 1.0).")
    parser.add_argument("--offset-x", type=float, default=None, help="Override lateral X offset (mm).")
    parser.add_argument("--offset-z", type=float, default=None, help="Override lateral Z offset (mm).")
    parser.add_argument("--guide", action="store_true", help="Force-enable the 30 deg passive guide collar.")
    parser.add_argument("--no-guide", action="store_true", help="Force-disable the passive guide collar.")
    parser.add_argument(
        "--gravity",
        choices=["lunar_surface", "earth_reference"],
        default=None,
        help="Override gravity profile (lunar_surface=1/6g, earth_reference=1g).",
    )
    parser.add_argument("--camera", default="cam_closeup", choices=["cam_closeup", "cam_overview", "cam_top", "wrist_mounted_camera"], help="Initial camera preset.")
    args = parser.parse_args()

    if args.list:
        for sid, cfg in scenarios.items():
            print(f"  {sid:40s}  ({cfg.policy_name}, guide={cfg.use_passive_guide}, off={cfg.lateral_offset_mm})")
        return

    cfg = scenarios[args.scenario]
    overrides = {}
    if args.offset_x is not None or args.offset_z is not None:
        ox = args.offset_x if args.offset_x is not None else cfg.lateral_offset_mm[0]
        oz = args.offset_z if args.offset_z is not None else cfg.lateral_offset_mm[1]
        overrides["lateral_offset_mm"] = (ox, oz)
    if args.guide:
        overrides["use_passive_guide"] = True
    if args.no_guide:
        overrides["use_passive_guide"] = False
    if args.gravity is not None:
        overrides["gravity_profile"] = args.gravity
    if overrides:
        cfg = replace(cfg, **overrides)

    print(f"Loading NASA iMETRO + LunArmBench scene for: {cfg.title}")
    env = IMetroConnectorEnv(cfg)
    policy = get_policy(cfg.policy_name)

    dt = env.scene_opts.timestep
    render_every = 8  # ~62.5 Hz viewer sync at 500 Hz physics
    step_counter = 0

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        # Select requested camera preset
        cam_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera)
        if cam_id >= 0:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = cam_id

        t_wall_start = time.perf_counter()

        def _sync_cb(e: IMetroConnectorEnv, obs, truth, phase: str, declared: str) -> None:
            nonlocal step_counter
            step_counter += 1
            if not viewer.is_running():
                return
            if step_counter % render_every == 0:
                viewer.sync()
                target_wall = (step_counter * dt) / max(0.05, args.speed)
                sleep_s = target_wall - (time.perf_counter() - t_wall_start)
                if sleep_s > 0:
                    time.sleep(sleep_s)

        pol_summary = policy.run(env, frame_cb=_sync_cb)
        manifest = env.build_episode_manifest(pol_summary)
        verdict = evaluate_trace(manifest, env.telemetry, pol_summary)

        print("\n" + "=" * 84)
        print(f"SCENARIO:          {cfg.title}")
        print(f"POLICY CLAIM:      {pol_summary['declared_outcome']}")
        print(f"NAIVE JUDGE:       {verdict['naive_judge_verdict']}" + ("  [FALSE POSITIVE!]" if verdict["naive_false_positive"] else ""))
        print(f"LUNARMBENCH JUDGE: {verdict['lunarmbench_verdict']}")
        m = verdict["metrics"]
        print(
            f"METRICS:           maxDepth={m['max_depth_mm']:.1f}mm -> finalDepth={m['final_depth_mm']:.1f}mm "
            f"(backout={m['post_release_backout_mm']:.1f}mm) | peakForce={m['peak_force_n']:.1f}N | load={m['final_load_power_w']:.1f}W"
        )
        for line in verdict["contributing_evidence"]:
            print(f"EVIDENCE:          {line}")
        if verdict["operator_evidence_packet"]:
            print("OPERATOR PACKET:  ", json.dumps(verdict["operator_evidence_packet"], indent=2))
        print("=" * 84)
        print("Episode finished. Orbit/inspect the final state in the 3D window, then close it to exit.")

        while viewer.is_running():
            viewer.sync()
            time.sleep(0.03)


if __name__ == "__main__":
    main()
