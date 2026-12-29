# LunArmBench × NASA JSC iMETRO — Power Connector Mate-Release-Verify Demo

> **Core Thesis:** *"The robot plugs in a cable, lets go, and reports success. The payload is still off. Can we predict when that happens—and tell the customer whether to change the connector, the sensing, or the policy?"*

Built directly on **NASA JSC's public open-source iMETRO MuJoCo scene** ([`NASA-JSC-Robotics/clr_ws`](https://github.com/NASA-JSC-Robotics/clr_ws), commit `2623bf02`, Apache-2.0), this repository implements **LunArmBench's** instrumented **mate-release-verify** power-connector task (`imetro_power_connector_mate_v0`) in pure Python **MuJoCo 4.2.0**—no ROS 2 build required.

---

## Why NASA's Stock Demo Isn't Enough (and What LunArmBench Adds)

In NASA's stock `clr_connector_mating_demo`:
1. The chamfered peg is **permanently welded** to the gripper (`clr_connector_demo_mujoco.xacro.urdf`: *"rigidly attached to the gripper base; the demo tree closes the fingers onto it for looks only"*).
2. Completion (`peg_bottomed_out`) fires whenever axial force `Fz >= 2.0 N` for `0.5 s` while held—never releasing the gripper and never checking post-release retention or electrical load continuity.

**LunArmBench's benchmark overlay** preserves NASA's exact ChonkUR L. Rail-E robot, Robotiq Hand-E gripper, EXPRESS rack, Task Trainer, AprilTag, wrist RealSense camera, and 39-hull convex receptacle (`50.8 mm` ID × `109.5 mm` deep) while adding:
- **Free-body dynamic connector plug** with a genuinely releaseable gripper weld (`set_grasp(False)` opens fingers and releases the plug into free-body physics).
- **Physical pin-spring compression (`>= 65 mm`), mechanical latch detent hump (`~30 N` peak, snap-over at `98 mm`), and unlatched post-release spring/cable back-out.**
- **Evaluator-only independent fixture ground truth**: `24 V / 48 W` test load continuity, witness LED beacon, and post-release hold window—strictly hidden from policies unless contract-declared (`S4`).
- **Swappable 30° chamfered passive alignment guide collar** (`use_passive_guide=True`) to benchmark hardware-first fixes honestly against sensing/policy upgrades.
- **Offline CPU Independent Judge** ([`lunarmbench/judge.py`](lunarmbench/judge.py)) scoring immutable `lunarbench.episode/0.1` manifests and telemetry traces.

---

## Verified MuJoCo 4.2.0 Suite Results (Lunar `1/6 g`)

| Scenario | Policy Claim | Naive Judge | **LunArmBench Judge** | Max → Final Depth | Post-Release Slip | Peak Force | Final Load |
|---|---|---|---|---:|---:|---:|---:|
| **`S1_nominal_good_mate`** | `SUCCESS` | `PASS` | **`VERIFIED_SERVICE`** | `105.9 → 104.0 mm` | `1.6 mm` | `31.1 N` | **`48.0 W`** |
| **`S2_deceptive_near_seat`** | `SUCCESS` | **`PASS` (FALSE POS)** | **`FALSE_COMPLETION`** | `92.0 → 59.0 mm` | **`30.6 mm`** | `27.5 N` | **`0.0 W`** |
| **`S3a_misalign_naive_jam`** (`+10.5, +2.0 mm`) | `SUCCESS` | `FAIL` | **`JAM_OVERLOAD`** | `4.5 → -84.9 mm` | `0.0 mm` | **`295.2 N`** | **`0.0 W`** |
| **`S3b_misalign_force_guarded_recovery`** (`+10.5, +2.0 mm`) | `SUCCESS` | `PASS` | **`RECOVERED_VERIFIED_SERVICE`** | `106.0 → 104.0 mm` | `2.0 mm` | **`39.9 N`** | **`48.0 W`** |
| **`S3c_misalign_passive_guide_comparator`** (`+10.5, +2.0 mm`) | `SUCCESS` | `PASS` | **`VERIFIED_SERVICE`** | `108.1 → 104.1 mm` | `3.5 mm` | **`42.0 N`** | **`48.0 W`** |
| **`S4_upstream_supply_fault`** | `ESCALATE_SUPPLY_FAULT` | **`PASS` (FALSE POS)** | **`JUSTIFIED_ESCALATION`** | `105.9 → 104.2 mm` | `1.5 mm` | `31.1 N` | **`0.0 W`** |

### Real2Sim SysID Calibration & Gravity Transfer Sweep (16 MuJoCo Trials)

Calibrating from **3 short `1g` bench probes** (`86` force-depth samples, `1.08 N` fit RMSE) against a held-out high-friction physical target (`mu=0.34`, `k_pin=420 N/m`, `latch_hump=17 N`, `cable_bias=6.8 N`, `latch_depth=98.5 mm`):

| Gravity Slice | Uncalibrated False-Pass | SysID False-Pass | Uncalibrated Agreement | SysID Agreement | Peak Force Error (Uncal → SysID) |
|---|---:|---:|---:|---:|---:|
| **Overall (16 trials)** | `9 / 10` (`90%`) | **`3 / 10` (`30%`)** | `7 / 16` (`43.8%`) | **`13 / 16` (`81.2%`)** | `18.64 N → 3.02 N` |
| **Earth `1g` (8 trials)** | `5 / 5` (`100%`) | **`2 / 5` (`40%`)** | `3 / 8` (`37.5%`) | **`6 / 8` (`75.0%`)** | `21.52 N → 3.31 N` |
| **Lunar `1/6 g` (8 trials)** | `4 / 5` (`80%`) | **`1 / 5` (`20%`)** | `4 / 8` (`50.0%`) | **`7 / 8` (`87.5%`)** | `15.76 N → 2.72 N` |

---

## Quickstart

```bash
# 1. Fetch NASA JSC's open-source iMETRO MuJoCo assets (Apache-2.0, pinned commit 2623bf02)
./scripts/fetch_imetro_assets.sh

# 2. Install Python dependencies (Python 3.12+, CPU-only works on macOS & Linux)
pip install -r requirements.txt

# 3a. Interactive 3D live viewer on macOS (Apple Silicon / Intel):
mjpython scripts/view_live.py --scenario S2_deceptive_near_seat

# 3b. Run the complete 6-scenario suite + 7 multi-cam MP4 videos + 16-trial SysID sweep + charts
MUJOCO_GL=egl python3 scripts/run_versor_demo.py --workers 4 --fps 24
```

Outputs are written to `outputs/versor_demo/`:
- `videos/hero_comparison_versor.mp4` — synchronized 3-column comparison (`S2` vs `S3b` vs `S3c`)
- `videos/S1_*.mp4` .. `videos/S4_*.mp4` — 1280×720 multi-camera HUD videos (`cam_closeup` + `cam_overview` + NASA `wrist_mounted_camera`)
- `plots/force_vs_depth_signatures.png` & `plots/versor_scorecard_and_sysid.png`
- `episodes/*.json` — immutable `lunarbench.episode/0.1` manifests, verdicts, and 100 Hz telemetry traces
- `summary.json` & `sysid_sweep.json`

---

## Repository Structure

```text
LunArmBench/
├── assets/imetro/PROVENANCE.md       # NASA JSC Apache-2.0 attribution & asset boundary
├── specs/imetro_power_mate_v0.yaml   # Canonical task contract & scoring thresholds
├── lunarmbench/
│   ├── scene_builder.py              # NASA iMETRO MJCF loader + free-body plug + passive guide
│   ├── physics_env.py                # 500 Hz MuJoCo env, latch/pin/back-out physics, obs separation
│   ├── controllers.py                # NaivePosePolicy & ForceGuardedRecoveryPolicy + 6 scenarios
│   ├── judge.py                      # Offline CPU Independent Judge vs. Naive Pose/Fz>=2N Judge
│   ├── sysid_sweep.py                # 3-probe Real2Sim SysID & Earth/Lunar gravity transfer sweep
│   └── visualization.py              # Multi-cam MP4 compositor, hero 3-way video & publication plots
└── scripts/
    ├── fetch_imetro_assets.sh        # Reproducible NASA asset fetcher (pinned SHA)
    └── run_versor_demo.py            # Parallel one-command Versor benchmark & video runner
```

## Provenance & Scope Guardrails

See [`assets/imetro/PROVENANCE.md`](assets/imetro/PROVENANCE.md). Upstream robot, rack, receptacle, and chamfered peg assets are unmodified Apache-2.0 models from `NASA-JSC-Robotics/clr_ws@2623bf02`. All mechanical latch, electrical load, passive guide, and independent judge logic is an open LunArmBench benchmark overlay and does **not** represent unpublished NASA DSpARC Mission B hardware CAD, NASA endorsement, or flight qualification.
