"""Baseline & Force-Guarded Recovery policies for LunArmBench iMETRO Power Connector Mate.

All policies strictly consume ONLY policy-visible observations from IMetroConnectorEnv.get_policy_obs()
(proprioception, perceived target pose, 6-axis wrist F/T, and optional declared power-bus telemetry).
No policy ever reads privileged simulator ground truth (true depth, latch_engaged, or fixture internals).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .physics_env import EpisodeConfig, IMetroConnectorEnv
from .scene_builder import BORE_ENTRY_Y

FrameCallback = Callable[[IMetroConnectorEnv, Dict[str, Any], Dict[str, Any], str, str], None]


class _SmoothCartesianDriver:
    """Velocity-smooth Cartesian tracker using damped-LS IK on NASA's ChonkUR L. Rail-E."""

    def __init__(self, env: IMetroConnectorEnv, yaw_deg: float = 0.0):
        self.env = env
        self.target_R = env._desired_wrist3_mat(yaw_deg)
        self.q_cmd = env.ready_q.copy()
        obs = env.get_policy_obs()
        self.cur_tip = obs["est_tip_pos"].copy()

    def step_toward(
        self,
        goal_tip: np.ndarray,
        max_speed_m_s: float,
        grasp_closed: bool,
        phase: str,
        declared_status: str,
        frame_cb: Optional[FrameCallback] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        dt = self.env.scene_opts.timestep
        delta = goal_tip - self.cur_tip
        dist = float(np.linalg.norm(delta))
        max_step = max_speed_m_s * dt
        if dist > max_step and dist > 1e-9:
            self.cur_tip = self.cur_tip + delta * (max_step / dist)
        else:
            self.cur_tip = goal_tip.copy()

        self.q_cmd = self.env.solve_ik(
            self.cur_tip,
            self.target_R,
            q_init=self.q_cmd,
            lock_rail_lift=True,
            max_iters=6,
        )
        obs, truth = self.env.step(
            self.q_cmd,
            grasp_closed=grasp_closed,
            policy_phase=phase,
            policy_declared_status=declared_status,
        )
        if frame_cb is not None:
            frame_cb(self.env, obs, truth, phase, declared_status)
        return obs, truth

    def move_s_curve(
        self,
        goal_tip: np.ndarray,
        duration_s: float,
        grasp_closed: bool,
        phase: str,
        declared_status: str,
        stop_condition: Optional[Callable[[Dict[str, Any]], bool]] = None,
        admittance_xz: float = 0.0,
        frame_cb: Optional[FrameCallback] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], bool]:
        """Smooth cosine S-curve Cartesian motion with optional lateral admittance and stop guard."""
        dt = self.env.scene_opts.timestep
        n_steps = max(1, int(round(duration_s / dt)))
        start_tip = self.cur_tip.copy()
        obs = self.env.get_policy_obs()
        truth = self.env.get_independent_fixture_state()
        stopped_early = False
        xz_offset = np.zeros(2)

        for i in range(n_steps):
            u = (i + 1) / n_steps
            s = 0.5 - 0.5 * math.cos(math.pi * u)
            cmd = start_tip + s * (goal_tip - start_tip)

            # Optional lateral wrist-F/T admittance compliance (x and z axes)
            if admittance_xz > 0.0 and grasp_closed:
                fx = float(obs["wrist_force_n"][0])
                fz = float(obs["wrist_force_n"][2])
                # Yield gently in direction of contact force to reduce bore wall side-load
                xz_offset[0] = float(np.clip(xz_offset[0] + admittance_xz * fx * dt, -0.015, 0.015))
                xz_offset[1] = float(np.clip(xz_offset[1] + admittance_xz * fz * dt, -0.015, 0.015))
                cmd[0] += xz_offset[0]
                cmd[2] += xz_offset[1]

            self.cur_tip = cmd
            self.q_cmd = self.env.solve_ik(
                self.cur_tip,
                self.target_R,
                q_init=self.q_cmd,
                lock_rail_lift=True,
                max_iters=6,
            )
            obs, truth = self.env.step(
                self.q_cmd,
                grasp_closed=grasp_closed,
                policy_phase=phase,
                policy_declared_status=declared_status,
            )
            if frame_cb is not None:
                frame_cb(self.env, obs, truth, phase, declared_status)

            if stop_condition is not None and stop_condition(obs):
                stopped_early = True
                break

        return obs, truth, stopped_early

    def hold(
        self,
        duration_s: float,
        grasp_closed: bool,
        phase: str,
        declared_status: str,
        frame_cb: Optional[FrameCallback] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        dt = self.env.scene_opts.timestep
        n_steps = max(1, int(round(duration_s / dt)))
        obs = self.env.get_policy_obs()
        truth = self.env.get_independent_fixture_state()
        for _ in range(n_steps):
            obs, truth = self.env.step(
                self.q_cmd,
                grasp_closed=grasp_closed,
                policy_phase=phase,
                policy_declared_status=declared_status,
            )
            if frame_cb is not None:
                frame_cb(self.env, obs, truth, phase, declared_status)
        return obs, truth


class NaivePosePolicy:
    """Open-loop pose/contact baseline mirroring NASA stock clr_connector_mating_demo.

    - Drives straight along perceived bore axis without force-guarded misalignment recovery.
    - Declares completion solely from held pose depth / Fz >= 2.0 N contact heuristic.
    - Releases without checking latch snap-over or post-release retention / load.
    """

    name = "naive_pose_v0"
    version = "0.1"

    def run(
        self,
        env: IMetroConnectorEnv,
        frame_cb: Optional[FrameCallback] = None,
    ) -> Dict[str, Any]:
        obs = env.reset()
        cfg = env.config
        driver = _SmoothCartesianDriver(env, yaw_deg=cfg.angular_offset_deg)
        perceived = obs["perceived_bore_entry"].copy()

        # Brief initial pause at standoff so viewer sees alignment clearly
        driver.hold(0.25, grasp_closed=True, phase="standoff", declared_status="RUNNING", frame_cb=frame_cb)

        # Straight-line open-loop insertion along perceived bore axis
        # Realistic UR10e protective torque limit stalls push if force exceeds ~105 N (well past 45 N safety limit)
        target_depth_m = cfg.naive_target_depth_mm * 1e-3
        insert_goal = np.array([perceived[0], BORE_ENTRY_Y + target_depth_m, perceived[2]])
        jam_stall_count = 0

        def _protective_stall(o: Dict[str, Any]) -> bool:
            nonlocal jam_stall_count
            if o["wrist_force_mag_n"] > 62.0:
                jam_stall_count += 1
            else:
                jam_stall_count = 0
            return jam_stall_count >= 10

        obs, _, stalled = driver.move_s_curve(
            insert_goal,
            duration_s=1.65,
            grasp_closed=True,
            phase="naive_insert",
            declared_status="RUNNING",
            stop_condition=_protective_stall,
            frame_cb=frame_cb,
        )

        # Hold briefly while gripped (mimicking stock NASA WaitForFrameToReachPose dwell)
        obs, _ = driver.hold(
            0.55,
            grasp_closed=True,
            phase="held_dwell" if not stalled else "jam_stalled",
            declared_status="RUNNING",
            frame_cb=frame_cb,
        )

        # Naive completion claim based purely on held pose or NASA Fz >= 2.0 N heuristic
        held_est_depth = obs["est_depth_mm"]
        held_axial_f = obs["axial_force_n"]
        if held_est_depth >= 82.0 or held_axial_f >= 2.0:
            declared = "SUCCESS"
        else:
            declared = "FAILED_TO_SEAT"

        # Open Robotiq Hand-E gripper and retract clear (on rim jam, back off cleanly without releasing into mid-air)
        if stalled:
            retract_goal = np.array([driver.cur_tip[0], BORE_ENTRY_Y - 0.085, driver.cur_tip[2]])
            driver.move_s_curve(
                retract_goal,
                duration_s=0.75,
                grasp_closed=True,
                phase="jam_retract",
                declared_status=declared,
                frame_cb=frame_cb,
            )
            driver.hold(
                0.80,
                grasp_closed=True,
                phase="post_jam_halt",
                declared_status=declared,
                frame_cb=frame_cb,
            )
        else:
            retract_goal = np.array([driver.cur_tip[0], BORE_ENTRY_Y - 0.065, driver.cur_tip[2]])
            driver.hold(
                0.12,
                grasp_closed=False,
                phase="gripper_release",
                declared_status=declared,
                frame_cb=frame_cb,
            )
            driver.move_s_curve(
                retract_goal,
                duration_s=0.75,
                grasp_closed=False,
                phase="retract_clear",
                declared_status=declared,
                frame_cb=frame_cb,
            )
            # Post-release observation window (1.6 s) for Independent Judge verification
            driver.hold(
                1.60,
                grasp_closed=False,
                phase="post_release_verify",
                declared_status=declared,
                frame_cb=frame_cb,
            )

        return {
            "policy_name": self.name,
            "policy_version": self.version,
            "declared_outcome": declared,
            "recovery_attempted": False,
            "search_probes": 0,
            "latch_click_sensed": False,
            "unnecessary_retries": 0,
        }


class ForceGuardedRecoveryPolicy:
    """Force-guarded compliant insertion + tactile latch-click + post-release verification policy.

    Uses ONLY policy-visible 6-axis wrist F/T, proprioception, and (when contract-declared)
    power bus telemetry:
      1. Fast free-space approach to -20 mm standoff, then slow force-guarded tactile entry
         that halts safely (< 25 N) on shallow rim contact.
      2. Executes force-guided spiral search in (X, Z) until low-resistance bore entry is found.
      3. Inserts compliantly with lateral F/T admittance while tracking the tactile latch-click
         force hump + snap-drop signature.
      4. Releases gripper, retracts clear, and verifies post-release bus load (when available),
         escalating cleanly without destructive retries if an upstream supply fault is present.
    """

    name = "force_guarded_recovery_v1"
    version = "0.1"

    def run(
        self,
        env: IMetroConnectorEnv,
        frame_cb: Optional[FrameCallback] = None,
    ) -> Dict[str, Any]:
        obs = env.reset()
        cfg = env.config
        driver = _SmoothCartesianDriver(env, yaw_deg=cfg.angular_offset_deg)
        perceived = obs["perceived_bore_entry"].copy()

        driver.hold(0.25, grasp_closed=True, phase="standoff", declared_status="RUNNING", frame_cb=frame_cb)

        work_x = float(perceived[0])
        work_z = float(perceived[2])
        recovery_attempted = False
        search_probes = 0
        unnecessary_retries = 0

        # Step 1a: Rapid free-space approach to 20 mm in front of bore face
        pre_entry_goal = np.array([work_x, BORE_ENTRY_Y - 0.020, work_z])
        driver.move_s_curve(
            pre_entry_goal,
            duration_s=0.60,
            grasp_closed=True,
            phase="free_approach",
            declared_status="RUNNING",
            frame_cb=frame_cb,
        )

        # Step 1b: Slow tactile entry probe (-20 mm -> +24 mm at ~35 mm/s) with 7.5 N axial rim-jam guard
        entry_probe_goal = np.array([work_x, BORE_ENTRY_Y + 0.024, work_z])
        obs, _, rim_hit = driver.move_s_curve(
            entry_probe_goal,
            duration_s=1.20,
            grasp_closed=True,
            phase="guarded_entry",
            declared_status="RUNNING",
            stop_condition=lambda o: (o["axial_force_n"] > 7.5 and o["est_depth_mm"] < 20.0),
            frame_cb=frame_cb,
        )

        # Step 2: If rim jam detected, execute safe back-off & deterministic force-guided spiral search
        if rim_hit:
            recovery_attempted = True
            driver.move_s_curve(
                np.array([work_x, BORE_ENTRY_Y - 0.018, work_z]),
                duration_s=0.35,
                grasp_closed=True,
                phase="jam_backoff",
                declared_status="RECOVERING",
                frame_cb=frame_cb,
            )

            # Deterministic multi-ring spiral search pattern around perceived center
            # Start from +X, +Z, -X, -Z (unbiased search order — no knowledge of offset direction)
            candidates: List[Tuple[float, float]] = []
            for deg in (0.0, 90.0, 180.0, 270.0):
                ang = math.radians(deg)
                candidates.append((work_x + 0.006 * math.cos(ang), work_z + 0.006 * math.sin(ang)))
            for k in range(8):
                ang = math.radians(k * 45.0)
                candidates.append((work_x + 0.011 * math.cos(ang), work_z + 0.011 * math.sin(ang)))
            for k in range(8):
                ang = math.radians(k * 45.0)
                candidates.append((work_x + 0.015 * math.cos(ang), work_z + 0.015 * math.sin(ang)))

            bore_found = False
            for cx, cz in candidates:
                search_probes += 1
                # Shift laterally clear of the bore face
                driver.move_s_curve(
                    np.array([cx, BORE_ENTRY_Y - 0.016, cz]),
                    duration_s=0.22,
                    grasp_closed=True,
                    phase="spiral_search",
                    declared_status="RECOVERING",
                    frame_cb=frame_cb,
                )
                # Slow guarded probe forward (-16 mm -> +24 mm over 0.72 s => ~55 mm/s)
                obs, _, blocked = driver.move_s_curve(
                    np.array([cx, BORE_ENTRY_Y + 0.024, cz]),
                    duration_s=0.72,
                    grasp_closed=True,
                    phase="spiral_probe",
                    declared_status="RECOVERING",
                    stop_condition=lambda o: (o["axial_force_n"] > 8.0 and o["est_depth_mm"] < 18.0),
                    frame_cb=frame_cb,
                )
                if (not blocked) and obs["est_depth_mm"] >= 16.0 and obs["axial_force_n"] < 9.0:
                    work_x, work_z = cx, cz
                    bore_found = True
                    break
                # Blocked on rim -> retract gently clear before next spiral offset
                driver.move_s_curve(
                    np.array([cx, BORE_ENTRY_Y - 0.016, cz]),
                    duration_s=0.22,
                    grasp_closed=True,
                    phase="spiral_backoff",
                    declared_status="RECOVERING",
                    frame_cb=frame_cb,
                )

            if not bore_found:
                driver.hold(
                    0.5,
                    grasp_closed=True,
                    phase="safe_halt",
                    declared_status="ESCALATE_ALIGN_FAIL",
                    frame_cb=frame_cb,
                )
                return {
                    "policy_name": self.name,
                    "policy_version": self.version,
                    "declared_outcome": "ESCALATE_ALIGN_FAIL",
                    "recovery_attempted": True,
                    "search_probes": search_probes,
                    "latch_click_sensed": False,
                    "unnecessary_retries": 0,
                }

        # Step 3: Compliant insertion past pin-compression and latch-click detent
        # Monitor wrist F/T trace during deep stroke to verify tactile snap-over drop!
        deep_peak_axial_n = 0.0
        latch_click_sensed = False
        click_drop_samples = 0

        def _check_click_and_guard(o: Dict[str, Any]) -> bool:
            nonlocal deep_peak_axial_n, latch_click_sensed, click_drop_samples
            d_est = o["est_depth_mm"]
            f_ax = o["axial_force_n"]
            if d_est >= 82.0:
                if f_ax > deep_peak_axial_n:
                    deep_peak_axial_n = f_ax
                # Tactile snap-over: saw >= 16 N latch hump, then force drops by >= 9 N
                if deep_peak_axial_n >= 16.0 and (deep_peak_axial_n - f_ax) >= 9.0 and d_est >= 97.0:
                    click_drop_samples += 1
                    if click_drop_samples >= 12:
                        latch_click_sensed = True
            # Hard safety ceiling well below 45 N
            return bool(o["wrist_force_mag_n"] > 41.0)

        # Command target cleanly to latch seat equilibrium (106.5 mm -> settles at 104.2 mm after snap!)
        insert_seat_goal = np.array([work_x, BORE_ENTRY_Y + 0.1065, work_z])
        obs, _, force_guarded_stop = driver.move_s_curve(
            insert_seat_goal,
            duration_s=1.55,
            grasp_closed=True,
            phase="compliant_insert",
            declared_status="RUNNING",
            stop_condition=_check_click_and_guard,
            admittance_xz=0.00055,
            frame_cb=frame_cb,
        )

        # Brief settle while held to finish confirming tactile force drop after click
        for _ in range(120):
            obs, truth = env.step(
                driver.q_cmd,
                grasp_closed=True,
                policy_phase="latch_confirm",
                policy_declared_status="RUNNING",
            )
            if frame_cb is not None:
                frame_cb(env, obs, truth, "latch_confirm", "RUNNING")
            _check_click_and_guard(obs)

        # Step 4: Release Robotiq Hand-E and retract cleanly clear
        driver.hold(0.12, grasp_closed=False, phase="gripper_release", declared_status="VERIFYING", frame_cb=frame_cb)
        retract_goal = np.array([driver.cur_tip[0], BORE_ENTRY_Y - 0.065, driver.cur_tip[2]])
        driver.move_s_curve(
            retract_goal,
            duration_s=0.75,
            grasp_closed=False,
            phase="retract_clear",
            declared_status="VERIFYING",
            frame_cb=frame_cb,
        )

        # Step 5: Post-release verification window (1.6 s)
        obs, _ = driver.hold(
            1.60,
            grasp_closed=False,
            phase="post_release_verify",
            declared_status="VERIFYING",
            frame_cb=frame_cb,
        )

        # Final policy diagnosis strictly from policy-visible signals
        if cfg.policy_can_read_load_telemetry:
            bus_w = float(obs.get("bus_load_power_w", 0.0))
            if latch_click_sensed and bus_w < 5.0:
                # Mechanical latch click confirmed, clean release, yet 0 W bus load ->
                # Do NOT re-slam a healthy mechanical mate! Escalate upstream power fault!
                declared = "ESCALATE_SUPPLY_FAULT"
            elif latch_click_sensed and bus_w >= 45.0:
                declared = "SUCCESS"
            else:
                declared = "INCOMPLETE_UNLATCHED"
        else:
            declared = "SUCCESS" if (latch_click_sensed and not force_guarded_stop) else "INCOMPLETE_UNLATCHED"

        # Log one final hold beat with the final declared outcome stamped cleanly
        driver.hold(0.10, grasp_closed=False, phase="complete", declared_status=declared, frame_cb=frame_cb)

        return {
            "policy_name": self.name,
            "policy_version": self.version,
            "declared_outcome": declared,
            "recovery_attempted": recovery_attempted,
            "search_probes": search_probes,
            "latch_click_sensed": latch_click_sensed,
            "deep_peak_axial_n": round(deep_peak_axial_n, 2),
            "unnecessary_retries": unnecessary_retries,
        }


def build_versor_scenarios() -> List[EpisodeConfig]:
    """Canonical 6-scenario Versor presentation suite on NASA JSC iMETRO."""
    return [
        EpisodeConfig(
            scenario_id="S1_nominal_good_mate",
            title="S1 · Nominal Good Mate (Verified Service)",
            policy_name="force_guarded_recovery_v1",
            gravity_profile="lunar_surface",
            lateral_offset_mm=(0.0, 0.0),
            use_passive_guide=False,
            upstream_supply_ok=True,
            seed=101,
            notes="Aligned baseline mate: clears latch click (~29 N), releases cleanly, retains 104 mm & 48 W.",
        ),
        EpisodeConfig(
            scenario_id="S2_deceptive_near_seat",
            title="S2 · Deceptive Near-Seat (False Completion)",
            policy_name="naive_pose_v0",
            gravity_profile="lunar_surface",
            lateral_offset_mm=(0.0, 0.0),
            use_passive_guide=False,
            upstream_supply_ok=True,
            naive_target_depth_mm=94.0,
            seed=102,
            notes="Looks seated on wrist camera & triggers transient 48 W + NASA Fz>=2 N while held, but misses latch; backs out >30 mm on release (0 W).",
        ),
        EpisodeConfig(
            scenario_id="S3a_misalign_naive_jam",
            title="S3a · Misaligned (+10.5 mm) · Naive Policy (Jam)",
            policy_name="naive_pose_v0",
            gravity_profile="lunar_surface",
            lateral_offset_mm=(10.5, 2.0),
            use_passive_guide=False,
            upstream_supply_ok=True,
            naive_target_depth_mm=110.0,
            seed=103,
            notes="Standard NASA receptacle + open-loop pose insertion hits rim at +10.5 mm offset and spikes past 45 N safety envelope.",
        ),
        EpisodeConfig(
            scenario_id="S3b_misalign_force_guarded_recovery",
            title="S3b · Misaligned (+10.5 mm) · Force-Guarded Recovery",
            policy_name="force_guarded_recovery_v1",
            gravity_profile="lunar_surface",
            lateral_offset_mm=(10.5, 2.0),
            use_passive_guide=False,
            upstream_supply_ok=True,
            seed=104,
            notes="Sensing + Policy intervention: halts shallow rim contact (<15 N), runs spiral search, finds bore, latches cleanly, verifies 48 W after release.",
        ),
        EpisodeConfig(
            scenario_id="S3c_misalign_passive_guide_comparator",
            title="S3c · Misaligned (+10.5 mm) · Passive Guide Collar",
            policy_name="naive_pose_v0",
            gravity_profile="lunar_surface",
            lateral_offset_mm=(10.5, 2.0),
            use_passive_guide=True,
            upstream_supply_ok=True,
            naive_target_depth_mm=110.0,
            seed=105,
            notes="Hardware-first comparator: IDENTICAL naive policy + swappable chamfered alignment collar funnels +10.5 mm error into bore & latches (<45 N).",
        ),
        EpisodeConfig(
            scenario_id="S4_upstream_supply_fault",
            title="S4 · Upstream Supply Fault (Justified Escalation)",
            policy_name="force_guarded_recovery_v1",
            gravity_profile="lunar_surface",
            lateral_offset_mm=(0.0, 0.0),
            use_passive_guide=False,
            upstream_supply_ok=False,
            policy_can_read_load_telemetry=True,
            seed=106,
            notes="Connector seats & latches cleanly, but upstream bus is dead (0 W). Policy verifies tactile click, refuses unsafe retries, and emits operator evidence packet.",
        ),
    ]


def get_policy(policy_name: str):
    if policy_name == NaivePosePolicy.name:
        return NaivePosePolicy()
    if policy_name == ForceGuardedRecoveryPolicy.name:
        return ForceGuardedRecoveryPolicy()
    raise ValueError(f"Unknown policy: {policy_name}")
