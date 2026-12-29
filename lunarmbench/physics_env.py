"""MuJoCo 4.2.0 simulation environment for LunArmBench iMETRO Power Connector Mate-Release-Verify.

Separates:
  - Policy-visible observations (proprioception, wrist 6-axis F/T, noisy perceived target)
  - Evaluator-only independent fixture ground truth (true depth, latch switch, post-release
    retention hold, 24 V / 48 W test load continuity)

Physics model applies genuine axial contact-pin compression spring, mechanical latch detent
hump + snap-over lock, and unlatched post-release spring/cable back-out directly onto the
free-body MuJoCo connector_plug body.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np

from .scene_builder import (
    BORE_CENTER_XZ,
    BORE_ENTRY_Y,
    BORE_FLOOR_Y,
    PLUG_LENGTH,
    WRIST3_TO_PLUG_BASE_Z,
    SceneBuildOptions,
    build_imetro_model,
)

# Robot actuator indices in NASA's ChonkUR L. Rail-E MJCF
ARM_JOINT_NAMES = [
    "vention_rail_base_to_carriage",
    "ewellix_lift_lower_to_higher",
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
GRIPPER_ACTUATOR_NAME = "finger_1_joint"


@dataclass
class EpisodeConfig:
    scenario_id: str
    title: str
    policy_name: str
    gravity_profile: str = "lunar_surface"  # "lunar_surface" (1.62) | "earth_reference" (9.81)
    lateral_offset_mm: Tuple[float, float] = (0.0, 0.0)  # (dx, dz) perceived vs true bore center
    angular_offset_deg: float = 0.0
    use_passive_guide: bool = False
    upstream_supply_ok: bool = True
    # Physical contact / SysID parameters
    contact_friction_mu: float = 0.28
    pin_spring_stiffness_n_per_m: float = 380.0
    latch_hump_peak_n: float = 14.5
    cable_backout_bias_n: float = 5.5
    latch_engage_depth_mm: float = 98.0
    transient_continuity_depth_mm: float = 84.0
    # Policy/eval limits
    max_safe_force_n: float = 45.0
    nominal_load_power_w: float = 48.0
    ft_noise_std_n: float = 0.15
    seed: int = 42
    # Optional intentional stop depth for demonstrating deceptive near-seat failure
    naive_target_depth_mm: float = 112.0
    # Optional observation contract flag
    policy_can_read_load_telemetry: bool = False
    compact_habitat: bool = False
    notes: str = ""


class IMetroConnectorEnv:
    """Headless MuJoCo environment wrapping NASA's iMETRO ChonkUR L. Rail-E + LunArmBench overlay."""

    def __init__(self, config: EpisodeConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)

        grav_z = -1.62 if config.gravity_profile == "lunar_surface" else -9.81
        self.scene_opts = SceneBuildOptions(
            gravity=(0.0, 0.0, grav_z),
            use_passive_guide=config.use_passive_guide,
            receptacle_friction=config.contact_friction_mu,
            plug_friction=config.contact_friction_mu,
            guide_friction=min(0.14, config.contact_friction_mu * 0.5),
            timestep=0.002,
            compact_habitat=config.compact_habitat,
        )
        self.model, self.xml_sha256, _ = build_imetro_model(self.scene_opts)
        self.data = mujoco.MjData(self.model)

        # Cache MuJoCo IDs
        self.arm_jnt_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINT_NAMES
        ]
        self.arm_qpos_adrs = [int(self.model.jnt_qposadr[j]) for j in self.arm_jnt_ids]
        self.arm_dof_adrs = [int(self.model.jnt_dofadr[j]) for j in self.arm_jnt_ids]
        self.arm_act_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_JOINT_NAMES
        ]
        self.grip_act_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_ACTUATOR_NAME
        )
        self.f1_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_1_joint")
        self.f2_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_2_joint")
        self.f1_qadr = int(self.model.jnt_qposadr[self.f1_jnt])
        self.f2_qadr = int(self.model.jnt_qposadr[self.f2_jnt])

        self.wrist3_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "wrist_3_link")
        self.plug_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "connector_plug")
        self.recep_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "imetro_receptacle")
        self.plug_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "plug_freejoint")
        self.plug_qadr = int(self.model.jnt_qposadr[self.plug_jnt_id])
        self.plug_vadr = int(self.model.jnt_dofadr[self.plug_jnt_id])

        self.grasp_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper_plug_grasp_site"
        )
        self.plug_tip_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "plug_tip")
        self.plug_base_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "plug_base")
        self.bore_entry_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "receptacle_bore_entry"
        )
        self.bore_floor_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "receptacle_bore_floor"
        )
        self.ft_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ft_frame")

        self.weld_eq_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "gripper_plug_weld"
        )
        self.led_mat_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "mat_led_beacon"
        )

        # Sensor addresses
        self.ft_force_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, "tcp_fts_sensor_force"
        )
        self.ft_torque_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, "tcp_fts_sensor_torque"
        )
        self.ft_force_adr = int(self.model.sensor_adr[self.ft_force_id])
        self.ft_torque_adr = int(self.model.sensor_adr[self.ft_torque_id])

        # Internal physical fixture state
        self.latch_engaged: bool = False
        self.grasp_active: bool = True
        self.overload_tripped: bool = False
        self.ft_bias_world: np.ndarray = np.zeros(3)
        self.ft_filt_world: np.ndarray = np.zeros(3)
        self.ft_torque_filt_world: np.ndarray = np.zeros(3)
        self.ft_lpf_alpha: float = 0.08  # ~15 Hz 1st-order LPF at 500 Hz (typical UR10e/FT300)
        self.step_count: int = 0
        self.last_internal_axial_force_n: float = 0.0
        self.telemetry: List[Dict[str, Any]] = []

        # Solve clean ready pose in front of the receptacle
        self.standoff_y = BORE_ENTRY_Y - 0.115  # 115 mm in front of bore mouth
        self.ready_q = self._solve_initial_ready_q()

    def _desired_wrist3_mat(self, yaw_deg: float = 0.0) -> np.ndarray:
        """Rotation matrix for wrist_3_link so its +Z points along +Y (into receptacle bore)
        and its +Y points along world +Z (keeping NASA wrist_mounted_camera upright above gripper)."""
        th = math.radians(yaw_deg)
        z_axis = np.array([math.sin(th), math.cos(th), 0.0])
        y_axis = np.array([0.0, 0.0, 1.0])
        x_axis = np.cross(y_axis, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        return np.column_stack([x_axis, y_axis, z_axis])

    def solve_ik(
        self,
        target_tip_pos: np.ndarray,
        target_R: np.ndarray,
        q_init: Optional[np.ndarray] = None,
        lock_rail_lift: bool = True,
        max_iters: int = 80,
        damping: float = 1e-2,
    ) -> np.ndarray:
        """Damped least-squares IK for the plug tip frame (computed via wrist_3_link + offset)."""
        d_tmp = mujoco.MjData(self.model)
        if q_init is not None:
            for k, adr in enumerate(self.arm_qpos_adrs):
                d_tmp.qpos[adr] = q_init[k]
        else:
            # Clean seed directly opposite EXPRESS rack receptacle (x=0.28, y=1.12, z=1.10)
            seed = np.array([1.16, 0.36, -1.55, -1.35, 1.85, -0.50, 1.55, 0.0])
            for k, adr in enumerate(self.arm_qpos_adrs):
                d_tmp.qpos[adr] = seed[k]

        # Ensure lift mimic joint matches lift_higher
        mimic_j = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "middle_mimic_higher")
        if mimic_j >= 0:
            d_tmp.qpos[self.model.jnt_qposadr[mimic_j]] = 0.5 * d_tmp.qpos[self.arm_qpos_adrs[1]]

        # Target position for gripper_plug_grasp_site = target_tip_pos - PLUG_LENGTH * target_R[:, 2]
        target_base_pos = target_tip_pos - PLUG_LENGTH * target_R[:, 2]

        active_idx = list(range(2, 8)) if lock_rail_lift else list(range(8))
        dof_cols = [self.arm_dof_adrs[i] for i in active_idx]

        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))

        for _ in range(max_iters):
            if mimic_j >= 0:
                d_tmp.qpos[self.model.jnt_qposadr[mimic_j]] = 0.5 * d_tmp.qpos[self.arm_qpos_adrs[1]]
            mujoco.mj_kinematics(self.model, d_tmp)
            mujoco.mj_comPos(self.model, d_tmp)

            cur_pos = d_tmp.site_xpos[self.grasp_site_id].copy()
            cur_R = d_tmp.site_xmat[self.grasp_site_id].reshape(3, 3).copy()

            pos_err = target_base_pos - cur_pos
            R_err = target_R @ cur_R.T
            rot_vec = np.zeros(3)
            q_err = np.zeros(4)
            mujoco.mju_mat2Quat(q_err, R_err.flatten())
            mujoco.mju_quat2Vel(rot_vec, q_err, 1.0)

            err = np.concatenate([pos_err, 0.65 * rot_vec])
            if np.linalg.norm(pos_err) < 1e-4 and np.linalg.norm(rot_vec) < 1e-3:
                break

            mujoco.mj_jacSite(self.model, d_tmp, jacp, jacr, self.grasp_site_id)
            J = np.vstack([jacp[:, dof_cols], 0.65 * jacr[:, dof_cols]])

            JJt = J @ J.T + (damping**2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, err)
            dq = np.clip(dq, -0.15, 0.15)

            for loc_i, arm_i in enumerate(active_idx):
                adr = self.arm_qpos_adrs[arm_i]
                lo, hi = self.model.jnt_range[self.arm_jnt_ids[arm_i]]
                d_tmp.qpos[adr] = np.clip(d_tmp.qpos[adr] + dq[loc_i], lo + 0.02, hi - 0.02)

        return np.array([d_tmp.qpos[adr] for adr in self.arm_qpos_adrs], dtype=float)

    def _solve_initial_ready_q(self) -> np.ndarray:
        """Compute clean starting arm configuration directly aligned in front of receptacle."""
        dx, dz = self.config.lateral_offset_mm[0] * 1e-3, self.config.lateral_offset_mm[1] * 1e-3
        target_tip = np.array([BORE_CENTER_XZ[0] + dx, self.standoff_y, BORE_CENTER_XZ[1] + dz])
        target_R = self._desired_wrist3_mat(self.config.angular_offset_deg)
        return self.solve_ik(target_tip, target_R, q_init=None, lock_rail_lift=True, max_iters=140)

    def reconfigure(self, new_config: EpisodeConfig) -> None:
        """Update gravity, friction, passive-guide collision mask, and offsets in-place on the
        existing MjModel without recompiling XML (zero extra RAM allocation)."""
        self.config = new_config
        self.rng = np.random.default_rng(new_config.seed)

        grav_z = -1.62 if new_config.gravity_profile == "lunar_surface" else -9.81
        self.scene_opts.gravity = (0.0, 0.0, grav_z)
        self.model.opt.gravity[:] = [0.0, 0.0, grav_z]

        mu = float(new_config.contact_friction_mu)
        g_mu = min(0.14, mu * 0.5)
        self.scene_opts.use_passive_guide = bool(new_config.use_passive_guide)
        self.scene_opts.receptacle_friction = mu
        self.scene_opts.plug_friction = mu
        self.scene_opts.guide_friction = g_mu

        for g in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if gname.startswith("receptacle_col_") or gname == "plug_shaft_collision":
                self.model.geom_friction[g, 0] = mu
            elif gname.startswith("passive_guide_petal_"):
                self.model.geom_friction[g, 0] = g_mu
                flag = 1 if new_config.use_passive_guide else 0
                self.model.geom_contype[g] = flag
                self.model.geom_conaffinity[g] = flag

        self.ready_q = self._solve_initial_ready_q()

    def reset(self) -> Dict[str, Any]:
        """Deterministically reset robot, free-body plug, weld grasp, and fixture state."""
        mujoco.mj_resetData(self.model, self.data)
        self.latch_engaged = False
        self.grasp_active = True
        self.overload_tripped = False
        self.step_count = 0
        self.last_internal_axial_force_n = 0.0
        self.telemetry = []

        for k, adr in enumerate(self.arm_qpos_adrs):
            self.data.qpos[adr] = self.ready_q[k]
            self.data.ctrl[self.arm_act_ids[k]] = self.ready_q[k]

        mimic_j = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "middle_mimic_higher")
        if mimic_j >= 0:
            self.data.qpos[self.model.jnt_qposadr[mimic_j]] = 0.5 * self.ready_q[1]

        # Close gripper fingers around plug collar (q = 0.004 m)
        self.data.qpos[self.f1_qadr] = 0.004
        self.data.qpos[self.f2_qadr] = 0.004
        self.data.ctrl[self.grip_act_id] = 0.004

        mujoco.mj_forward(self.model, self.data)

        # Place free-body plug cleanly at gripper_plug_grasp_site
        p_grasp = self.data.site_xpos[self.grasp_site_id].copy()
        R_grasp = self.data.site_xmat[self.grasp_site_id].reshape(3, 3).copy()
        q_plug = np.zeros(4)
        mujoco.mju_mat2Quat(q_plug, R_grasp.flatten())
        self.data.qpos[self.plug_qadr : self.plug_qadr + 3] = p_grasp
        self.data.qpos[self.plug_qadr + 3 : self.plug_qadr + 7] = q_plug
        self.data.qvel[:] = 0.0
        self.data.eq_active[self.weld_eq_id] = 1
        mujoco.mj_forward(self.model, self.data)

        # Settle briefly in free space (0.16 s) and tare wrist F/T gravity bias
        for _ in range(80):
            mujoco.mj_step(self.model, self.data)

        f_w, t_w = self._read_raw_ft_world()
        self.ft_bias_world = f_w.copy()
        self.ft_filt_world = np.zeros(3)
        self.ft_torque_filt_world = t_w.copy()
        self._update_witness_led()
        return self.get_policy_obs()

    def _read_raw_ft_world(self) -> Tuple[np.ndarray, np.ndarray]:
        """Read 6-axis wrist F/T sensor transformed into world frame (external force on wrist+plug)."""
        f_local = self.data.sensordata[self.ft_force_adr : self.ft_force_adr + 3].copy()
        t_local = self.data.sensordata[self.ft_torque_adr : self.ft_torque_adr + 3].copy()
        R_ft = self.data.site_xmat[self.ft_site_id].reshape(3, 3)
        # External force acting on wrist_3_link + plug in world frame:
        #   gravity pulls along -Z -> f_world[2] = -m*g
        #   receptacle axial resistance pushing back along -Y -> f_world[1] = -F_resist
        f_world = -(R_ft @ f_local)
        t_world = -(R_ft @ t_local)
        return f_world, t_world

    def _compute_plug_geometry(self) -> Dict[str, float]:
        """Exact geometric state of the free-body connector plug relative to NASA's receptacle bore."""
        tip_pos = self.data.site_xpos[self.plug_tip_site_id]
        base_pos = self.data.site_xpos[self.plug_base_site_id]
        axis = tip_pos - base_pos
        axis_norm = float(np.linalg.norm(axis))
        axis_unit = axis / max(axis_norm, 1e-9)

        depth_m = float(tip_pos[1] - BORE_ENTRY_Y)
        dx_m = float(tip_pos[0] - BORE_CENTER_XZ[0])
        dz_m = float(tip_pos[2] - BORE_CENTER_XZ[1])
        radial_err_m = float(math.hypot(dx_m, dz_m))
        cos_ang = float(np.clip(axis_unit[1], -1.0, 1.0))
        ang_err_deg = float(math.degrees(math.acos(cos_ang)))

        grasp_pos = self.data.site_xpos[self.grasp_site_id]
        gripper_clearance_m = float(np.linalg.norm(grasp_pos - base_pos))

        return {
            "depth_m": depth_m,
            "depth_mm": depth_m * 1000.0,
            "dx_mm": dx_m * 1000.0,
            "dz_mm": dz_m * 1000.0,
            "radial_err_mm": radial_err_m * 1000.0,
            "angular_err_deg": ang_err_deg,
            "gripper_clearance_mm": gripper_clearance_m * 1000.0,
        }

    def _apply_connector_internal_forces(self) -> None:
        """Apply physical contact-pin compression, latch detent, retention & cable drag forces.

        All explicit stiffness and damping terms obey strict CFL stability margins for
        m = 0.35 kg, I = [0.0016, 0.0016, 0.00045] kg*m^2, dt = 0.002 s.
        """
        self.data.xfrc_applied[self.plug_body_id, :] = 0.0
        geom = self._compute_plug_geometry()
        d_m = geom["depth_m"]
        d_mm = geom["depth_mm"]
        r_mm = geom["radial_err_mm"]
        ang_deg = geom["angular_err_deg"]

        vx = float(self.data.qvel[self.plug_vadr + 0])
        vy = float(self.data.qvel[self.plug_vadr + 1])
        vz = float(self.data.qvel[self.plug_vadr + 2])
        wx, wy, wz = self.data.qvel[self.plug_vadr + 3 : self.plug_vadr + 6]

        fy_ext = 0.0
        fx_ext = 0.0
        fz_ext = 0.0
        tx_ext = 0.0
        ty_ext = 0.0
        tz_ext = 0.0

        inside_bore = (d_m > 0.008) and (r_mm < 15.0) and (ang_deg < 16.0)

        if inside_bore:
            # Check mechanical latch snap-over transition
            if (
                (not self.latch_engaged)
                and (d_mm >= self.config.latch_engage_depth_mm)
                and (r_mm < 6.5)
                and (ang_deg < 6.0)
            ):
                self.latch_engaged = True

            if self.latch_engaged:
                # Mechanical retention detent holds plug firmly around d_eq = 104.0 mm
                d_eq_m = 0.104
                err_y = d_m - d_eq_m
                fy_ext += -1400.0 * err_y - 32.0 * vy
                # Radial centering + anti-gravity sleeve support inside latched housing
                fx_ext += -450.0 * (geom["dx_mm"] * 1e-3) - 18.0 * vx
                fz_ext += -450.0 * (geom["dz_mm"] * 1e-3) - 18.0 * vz - self.scene_opts.gravity[2] * 0.35
                # Numerically safe angular damping (c*dt/I < 0.12)
                tx_ext = -0.05 * float(wx)
                ty_ext = -0.05 * float(wy)
                tz_ext = -0.02 * float(wz)
            else:
                # Viscous bore seal damping (safe explicit bound: c*dt/m = 0.22 << 2.0)
                fy_ext += (-38.0 if not self.grasp_active else -16.0) * vy

                # Contact-pin compression spring engages at d >= 65 mm
                if d_mm >= 65.0:
                    comp_m = (d_mm - 65.0) * 1e-3
                    f_pin = self.config.pin_spring_stiffness_n_per_m * comp_m
                    # Mechanical latch cantilever hump peaking at 94.5 mm (drops sharply past 98 mm)
                    hump = self.config.latch_hump_peak_n * math.exp(-0.5 * ((d_mm - 94.5) / 3.8) ** 2)
                    fy_ext += -(f_pin + hump)

                # Harness / cable back-out bias tapers smoothly to zero around d = 60 mm
                if d_mm > 60.0:
                    taper = float(np.clip((d_mm - 60.0) / 14.0, 0.0, 1.0))
                    fy_ext += -self.config.cable_backout_bias_n * taper

                # When unlatched and released inside bore, receptacle sleeve supports plug radially
                # while it slides back smoothly to rest near ~60-64 mm (visibly unseated & 0 W)
                if not self.grasp_active:
                    fx_ext += -320.0 * (geom["dx_mm"] * 1e-3) - 16.0 * vx
                    fz_ext += -320.0 * (geom["dz_mm"] * 1e-3) - 16.0 * vz - self.scene_opts.gravity[2] * 0.35
                    tx_ext = -0.04 * float(wx)
                    ty_ext = -0.04 * float(wy)
                    tz_ext = -0.015 * float(wz)
        elif not self.grasp_active:
            fy_ext += -12.0 * vy
            fx_ext += -10.0 * vx
            fz_ext += -10.0 * vz
            tx_ext = -0.02 * float(wx)
            ty_ext = -0.02 * float(wy)
            tz_ext = -0.01 * float(wz)

        self.data.xfrc_applied[self.plug_body_id, 0] = fx_ext
        self.data.xfrc_applied[self.plug_body_id, 1] = fy_ext
        self.data.xfrc_applied[self.plug_body_id, 2] = fz_ext
        self.data.xfrc_applied[self.plug_body_id, 3] = tx_ext
        self.data.xfrc_applied[self.plug_body_id, 4] = ty_ext
        self.data.xfrc_applied[self.plug_body_id, 5] = tz_ext
        self.last_internal_axial_force_n = float(max(0.0, -fy_ext))

    def set_grasp(self, closed: bool) -> None:
        """Close or genuinely release the Robotiq Hand-E grasp on the free-body plug."""
        was_active = self.grasp_active
        self.grasp_active = bool(closed)
        self.data.eq_active[self.weld_eq_id] = 1 if self.grasp_active else 0
        self.data.ctrl[self.grip_act_id] = 0.004 if self.grasp_active else 0.024
        if was_active and (not self.grasp_active):
            # Damp any transient constraint-release impulse so back-out is driven purely by connector physics
            self.data.qvel[self.plug_vadr : self.plug_vadr + 6] *= 0.1

    def get_independent_fixture_state(self) -> Dict[str, Any]:
        """Evaluator-only independent fixture ground truth (NEVER passed directly to naive policies)."""
        geom = self._compute_plug_geometry()
        d_mm = geom["depth_mm"]
        r_mm = geom["radial_err_mm"]
        ang_deg = geom["angular_err_deg"]

        in_pin_contact = (
            (d_mm >= self.config.transient_continuity_depth_mm)
            and (r_mm < 7.0)
            and (ang_deg < 7.0)
        )
        continuity_electrical = bool(in_pin_contact and self.config.upstream_supply_ok)
        load_power_w = float(self.config.nominal_load_power_w if continuity_electrical else 0.0)

        f_net = self.ft_filt_world
        t_net = self.ft_torque_filt_world
        # Receptacle pushes BACK along -Y on plug -> external force f_net[1] < 0 -> axial resistance = -f_net[1]
        axial_force_n = float(max(0.0, -f_net[1]))
        wrist_force_mag_n = float(np.linalg.norm(f_net))
        if wrist_force_mag_n > self.config.max_safe_force_n:
            self.overload_tripped = True

        finger_aperture_mm = float((self.data.qpos[self.f1_qadr] + self.data.qpos[self.f2_qadr]) * 1000.0)
        released_clear = bool((not self.grasp_active) and (geom["gripper_clearance_mm"] >= 75.0))

        return {
            "t_s": float(self.data.time),
            "depth_mm": round(d_mm, 3),
            "dx_mm": round(geom["dx_mm"], 3),
            "dz_mm": round(geom["dz_mm"], 3),
            "radial_err_mm": round(r_mm, 3),
            "angular_err_deg": round(ang_deg, 3),
            "grasp_active": bool(self.grasp_active),
            "finger_aperture_mm": round(finger_aperture_mm, 2),
            "gripper_clearance_mm": round(geom["gripper_clearance_mm"], 2),
            "released_clear": released_clear,
            "latch_engaged": bool(self.latch_engaged),
            "seated_true": bool(d_mm >= 97.0 and r_mm < 6.5 and ang_deg < 6.0),
            "in_pin_contact": bool(in_pin_contact),
            "upstream_supply_ok": bool(self.config.upstream_supply_ok),
            "continuity_ok": continuity_electrical,
            "load_power_w": round(load_power_w, 2),
            "wrist_force_world_n": [round(float(v), 3) for v in f_net],
            "wrist_torque_world_nm": [round(float(v), 3) for v in t_net],
            "axial_force_n": round(axial_force_n, 3),
            "wrist_force_mag_n": round(wrist_force_mag_n, 3),
            "internal_axial_load_n": round(self.last_internal_axial_force_n, 3),
            "overload": bool(self.overload_tripped),
        }

    def get_policy_obs(self) -> Dict[str, Any]:
        """Policy-visible observation bundle (strictly excludes hidden fixture ground truth)."""
        q_arm = np.array([self.data.qpos[adr] for adr in self.arm_qpos_adrs], dtype=float)
        qd_arm = np.array([self.data.qvel[adr] for adr in self.arm_dof_adrs], dtype=float)
        f_noisy = self.ft_filt_world + self.rng.normal(0.0, self.config.ft_noise_std_n, size=3)

        grasp_pos = self.data.site_xpos[self.grasp_site_id].copy()
        grasp_R = self.data.site_xmat[self.grasp_site_id].reshape(3, 3).copy()
        est_tip_pos = grasp_pos + PLUG_LENGTH * grasp_R[:, 2]

        dx = self.config.lateral_offset_mm[0] * 1e-3
        dz = self.config.lateral_offset_mm[1] * 1e-3
        perceived_bore_entry = np.array([BORE_CENTER_XZ[0] + dx, BORE_ENTRY_Y, BORE_CENTER_XZ[1] + dz])

        obs: Dict[str, Any] = {
            "t_s": float(self.data.time),
            "q_arm": q_arm,
            "qd_arm": qd_arm,
            "est_tip_pos": est_tip_pos,
            "est_tip_R": grasp_R,
            "perceived_bore_entry": perceived_bore_entry,
            "est_depth_mm": float((est_tip_pos[1] - BORE_ENTRY_Y) * 1000.0),
            "wrist_force_n": f_noisy,
            "axial_force_n": float(max(0.0, -f_noisy[1])),
            "wrist_force_mag_n": float(np.linalg.norm(f_noisy)),
            "wrist_torque_nm": self.ft_torque_filt_world.copy(),
            "grasp_active": bool(self.grasp_active),
            "finger_aperture_mm": float((self.data.qpos[self.f1_qadr] + self.data.qpos[self.f2_qadr]) * 1000.0),
        }
        if self.config.policy_can_read_load_telemetry:
            truth = self.get_independent_fixture_state()
            obs["bus_load_power_w"] = truth["load_power_w"]
        return obs

    def _update_witness_led(self) -> None:
        """Update the external fixture witness LED color from independent hardware truth."""
        if self.led_mat_id < 0:
            return
        st = self.get_independent_fixture_state()
        if st["overload"]:
            rgba = [0.95, 0.16, 0.16, 1.0]  # Red: overload/jam
        elif st["latch_engaged"] and st["continuity_ok"]:
            rgba = [0.10, 0.92, 0.42, 1.0]  # Bright Emerald: verified latched + 48 W power
        elif st["latch_engaged"] and not st["upstream_supply_ok"]:
            rgba = [0.95, 0.25, 0.25, 1.0]  # Red: mechanically latched, upstream supply fault
        elif st["in_pin_contact"]:
            rgba = [0.98, 0.72, 0.12, 1.0]  # Amber: transient pin contact (NOT latched!)
        else:
            rgba = [0.28, 0.33, 0.38, 1.0]  # Slate OFF
        self.model.mat_rgba[self.led_mat_id] = rgba

    def step(
        self,
        q_arm_target: np.ndarray,
        grasp_closed: bool = True,
        policy_phase: str = "init",
        policy_declared_status: str = "RUNNING",
        log_every: int = 5,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Advance physics by one 2 ms step with arm position targets & grasp command."""
        for k, act_id in enumerate(self.arm_act_ids):
            lo, hi = self.model.actuator_ctrlrange[act_id]
            self.data.ctrl[act_id] = float(np.clip(q_arm_target[k], lo, hi))

        if grasp_closed != self.grasp_active:
            self.set_grasp(grasp_closed)

        self._apply_connector_internal_forces()
        mujoco.mj_step(self.model, self.data)
        self.step_count += 1

        # Update low-pass filtered wrist F/T sensor reading
        f_raw, t_raw = self._read_raw_ft_world()
        a = self.ft_lpf_alpha
        self.ft_filt_world = (1.0 - a) * self.ft_filt_world + a * (f_raw - self.ft_bias_world)
        self.ft_torque_filt_world = (1.0 - a) * self.ft_torque_filt_world + a * t_raw

        self._update_witness_led()

        obs = self.get_policy_obs()
        truth = self.get_independent_fixture_state()

        if self.step_count % log_every == 0:
            rec = dict(truth)
            rec["est_depth_mm"] = round(obs["est_depth_mm"], 3)
            rec["policy_phase"] = policy_phase
            rec["policy_declared_status"] = policy_declared_status
            self.telemetry.append(rec)

        return obs, truth

    def build_episode_manifest(self, policy_metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Emit canonical lunarbench.episode/0.1 immutable episode manifest with SHA-256."""
        manifest = {
            "schema": "lunarbench.episode/0.1",
            "benchmark_version": "0.1.0-versor-demo",
            "task": {
                "id": "imetro_power_connector_mate_v0",
                "revision": 1,
                "composition": "mate_release_verify",
            },
            "interface": {
                "family": "imetro_clr_connector_50p8mm_v0",
                "upstream_repo": "https://github.com/NASA-JSC-Robotics/clr_ws",
                "upstream_commit": "2623bf02e0c619d5fa76649a984a532b8fcab95a",
                "passive_alignment_guide": self.config.use_passive_guide,
                "xml_sha256": self.xml_sha256,
            },
            "environment": {
                "domain_profile": self.config.gravity_profile,
                "gravity_m_s2": list(self.scene_opts.gravity),
                "contact_friction_mu": self.config.contact_friction_mu,
                "pin_spring_stiffness_n_per_m": self.config.pin_spring_stiffness_n_per_m,
                "latch_hump_peak_n": self.config.latch_hump_peak_n,
                "cable_backout_bias_n": self.config.cable_backout_bias_n,
                "upstream_supply_ok": self.config.upstream_supply_ok,
            },
            "perturbations": {
                "lateral_offset_mm": list(self.config.lateral_offset_mm),
                "angular_offset_deg": self.config.angular_offset_deg,
                "ft_noise_std_n": self.config.ft_noise_std_n,
            },
            "stack": {
                "robot": "NASA_JSC_ChonkUR_L_RailE_8DoF",
                "gripper": "Robotiq_HandE_DextIVR_v6",
                "policy": policy_metadata,
            },
            "observation_contract": {
                "tier": "core_wrist_ft",
                "privileged_policy_state": False,
                "policy_can_read_load_telemetry": self.config.policy_can_read_load_telemetry,
            },
            "backend": {
                "engine": f"mujoco=={mujoco.__version__}",
                "timestep_s": self.scene_opts.timestep,
            },
            "config": asdict(self.config),
        }
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest["spec_sha256"] = hashlib.sha256(canonical).hexdigest()
        return manifest
