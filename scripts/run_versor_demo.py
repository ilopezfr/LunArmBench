#!/usr/bin/env python3
"""One-command reproducible runner for the LunArmBench × NASA iMETRO Versor Demo.

Executes all 6 canonical MuJoCo 4.2.0 mate-release-verify scenarios on NASA JSC's
ChonkUR L. Rail-E iMETRO model in parallel across CPU workers, renders 24 fps
multi-camera MP4 videos + a 3-way hero comparison video, runs the Real2Sim SysID
& Earth/Lunar gravity sweep, scores every trace offline with the Independent Judge,
and exports structured artifacts.

Usage:
    MUJOCO_GL=egl python3 scripts/run_versor_demo.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from lunarmbench.controllers import build_versor_scenarios, get_policy
from lunarmbench.judge import evaluate_trace
from lunarmbench.physics_env import EpisodeConfig, IMetroConnectorEnv
from lunarmbench.sysid_sweep import run_sysid_and_gravity_sweep
from lunarmbench.visualization import (
    MultiCamEpisodeRecorder,
    render_hero_comparison_video,
    render_publication_charts,
)


def _downsample_telemetry(telemetry: List[Dict[str, Any]], max_points: int = 160) -> List[Dict[str, Any]]:
    if len(telemetry) <= max_points:
        return telemetry
    step = len(telemetry) / max_points
    indices = sorted(set(min(len(telemetry) - 1, int(round(i * step))) for i in range(max_points)))
    if indices[-1] != len(telemetry) - 1:
        indices.append(len(telemetry) - 1)
    return [telemetry[i] for i in indices]


def _run_scenario_worker(
    args: Tuple[EpisodeConfig, Path, bool, int],
) -> Dict[str, Any]:
    """Run one MuJoCo scenario + multi-cam MP4 rendering inside a worker process."""
    cfg, out_dir, skip_videos, fps = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    t0 = time.time()

    videos_dir = out_dir / "videos"
    episodes_dir = out_dir / "episodes"
    videos_dir.mkdir(parents=True, exist_ok=True)
    episodes_dir.mkdir(parents=True, exist_ok=True)

    env = IMetroConnectorEnv(cfg)
    policy = get_policy(cfg.policy_name)

    capture_every = max(1, int(round(500.0 / fps)))
    recorder = None
    if not skip_videos:
        recorder = MultiCamEpisodeRecorder(env, scenario_title=cfg.title, capture_every_steps=capture_every)

    pol_summary = policy.run(env, frame_cb=(recorder.on_step if recorder is not None else None))
    manifest = env.build_episode_manifest(pol_summary)
    verdict = evaluate_trace(manifest, env.telemetry, pol_summary)

    video_rel = None
    keyframes: List[Dict[str, Any]] = []
    hero_payload = None
    if recorder is not None:
        vpath = videos_dir / f"{cfg.scenario_id}.mp4"
        keyframes = recorder.stamp_final_verdict_and_save(verdict, vpath, hold_final_frames=32, fps=fps)
        video_rel = str(vpath.relative_to(REPO_ROOT))
        if cfg.scenario_id in (
            "S2_deceptive_near_seat",
            "S3b_misalign_force_guarded_recovery",
            "S3c_misalign_passive_guide_comparator",
        ):
            hero_payload = (
                list(recorder.closeup_frames),
                list(recorder.frame_meta),
                verdict,
            )
        recorder.close()

    ep_artifact = {
        "manifest": manifest,
        "policy_summary": pol_summary,
        "verdict": verdict,
        "telemetry": env.telemetry,
    }
    ep_path = episodes_dir / f"{cfg.scenario_id}.json"
    ep_path.write_text(json.dumps(ep_artifact, indent=2), encoding="utf-8")

    return {
        "scenario_id": cfg.scenario_id,
        "title": cfg.title,
        "notes": cfg.notes,
        "policy_name": cfg.policy_name,
        "use_passive_guide": cfg.use_passive_guide,
        "lateral_offset_mm": list(cfg.lateral_offset_mm),
        "upstream_supply_ok": cfg.upstream_supply_ok,
        "manifest": manifest,
        "policy_summary": pol_summary,
        "verdict": verdict,
        "video_path": video_rel,
        "episode_json": str(ep_path.relative_to(REPO_ROOT)),
        "telemetry": env.telemetry,
        "telemetry_compact": _downsample_telemetry(env.telemetry, max_points=160),
        "keyframes": keyframes,
        "hero_payload": hero_payload,
        "wall_s": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LunArmBench × NASA iMETRO Versor presentation suite.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "versor_demo",
        help="Output directory for videos, plots, manifests, and summary JSON.",
    )
    parser.add_argument("--workers", type=int, default=3, help="Parallel worker processes (default: 3).")
    parser.add_argument("--fps", type=int, default=24, help="Output video FPS (default: 24).")
    parser.add_argument("--skip-videos", action="store_true", help="Skip MP4 video rendering.")
    parser.add_argument("--skip-sysid", action="store_true", help="Skip the 16-trial SysID & gravity sweep.")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    videos_dir = out_dir / "videos"
    episodes_dir = out_dir / "episodes"
    plots_dir = out_dir / "plots"
    for d in (out_dir, videos_dir, episodes_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    scenarios = build_versor_scenarios()

    print("=" * 100)
    print(f"LunArmBench × NASA JSC iMETRO · Versor Benchmark Suite (MuJoCo 4.2.0, workers={args.workers}, fps={args.fps})")
    print("=" * 100)

    work_items = [(cfg, out_dir, args.skip_videos, args.fps) for cfg in scenarios]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            raw_results = list(pool.map(_run_scenario_worker, work_items))
    else:
        raw_results = [_run_scenario_worker(item) for item in work_items]

    hero_buffer: Dict[str, Any] = {}
    scenario_results: List[Dict[str, Any]] = []
    for res in raw_results:
        hp = res.pop("hero_payload", None)
        if hp is not None:
            hero_buffer[res["scenario_id"]] = hp
        scenario_results.append(res)
        v = res["verdict"]
        m = v["metrics"]
        ps = res["policy_summary"]
        print(
            f"[DONE] {res['scenario_id']:38s} | Pol={ps['declared_outcome']:21s} | "
            f"Naive={v['naive_judge_verdict']:4s} (FP={str(v['naive_false_positive']):5s}) | "
            f"LunArm={v['lunarmbench_verdict']:26s} | "
            f"D={m['max_depth_mm']:5.1f}->{m['final_depth_mm']:5.1f}mm (back={m['post_release_backout_mm']:4.1f}) | "
            f"pkF={m['peak_force_n']:5.1f}N | P={m['final_load_power_w']:4.1f}W ({res['wall_s']}s)"
        )

    # Render 3-way Hero Comparison MP4 (S2 vs S3b vs S3c)
    hero_video_rel = None
    if not args.skip_videos and len(hero_buffer) == 3:
        print("\n[VIDEO] Rendering 3-way Versor Hero Comparison MP4 (S2 vs S3b vs S3c)...")
        hero_panels = [
            (
                "S2 · Deceptive Near-Seat (Naive)",
                "Looks seated while held -> backs out on release",
                hero_buffer["S2_deceptive_near_seat"][0],
                hero_buffer["S2_deceptive_near_seat"][1],
                hero_buffer["S2_deceptive_near_seat"][2],
            ),
            (
                "S3b · +10.5 mm · Force-Guarded Policy",
                "Sensing + spiral search recovers (<45 N)",
                hero_buffer["S3b_misalign_force_guarded_recovery"][0],
                hero_buffer["S3b_misalign_force_guarded_recovery"][1],
                hero_buffer["S3b_misalign_force_guarded_recovery"][2],
            ),
            (
                "S3c · +10.5 mm · Passive Guide Collar",
                "Same naive policy + swappable chamfer funnel",
                hero_buffer["S3c_misalign_passive_guide_comparator"][0],
                hero_buffer["S3c_misalign_passive_guide_comparator"][1],
                hero_buffer["S3c_misalign_passive_guide_comparator"][2],
            ),
        ]
        hero_path = videos_dir / "hero_comparison_versor.mp4"
        render_hero_comparison_video(hero_panels, hero_path, fps=args.fps)
        hero_video_rel = str(hero_path.relative_to(REPO_ROOT))
        print(f"        Saved {hero_video_rel}")

    # Run Real2Sim / SysID & Gravity sensitivity sweep in parallel
    sysid_results: Dict[str, Any] = {}
    if not args.skip_sysid:
        print(f"\n[SYSID] Running Real2Sim SysID & Earth/Lunar Gravity Sweep (16 trials, workers={args.workers})...")
        t_s = time.time()
        sysid_results = run_sysid_and_gravity_sweep(max_workers=max(1, args.workers))
        (out_dir / "sysid_sweep.json").write_text(json.dumps(sysid_results, indent=2), encoding="utf-8")
        s_ov = sysid_results["summary_overall"]
        print(
            f"        Finished in {time.time() - t_s:.1f}s | "
            f"Uncalibrated False-Pass: {s_ov['uncalibrated_false_passes']}/{s_ov['target_failures']} "
            f"({s_ov['uncalibrated_false_pass_rate']*100:.0f}%) -> "
            f"SysID False-Pass: {s_ov['sysid_false_passes']}/{s_ov['target_failures']} "
            f"({s_ov['sysid_false_pass_rate']*100:.0f}%) | "
            f"Agreement: {s_ov['uncalibrated_agreement']}/{s_ov['total_trials']} -> "
            f"{s_ov['sysid_agreement']}/{s_ov['total_trials']}"
        )

    # Render publication figures
    plot_paths: Dict[str, str] = {}
    if sysid_results:
        print("\n[PLOTS] Rendering high-DPI telemetry & SysID charts...")
        plot_paths = render_publication_charts(scenario_results, sysid_results, plots_dir)
        for _, v in plot_paths.items():
            print(f"        Saved {Path(v).relative_to(REPO_ROOT)}")

    summary_scenarios = []
    for r in scenario_results:
        item = dict(r)
        item.pop("telemetry", None)
        summary_scenarios.append(item)

    summary = {
        "schema": "lunarbench.versor_demo_summary/0.1",
        "upstream_asset": {
            "repo": "https://github.com/NASA-JSC-Robotics/clr_ws",
            "commit": "2623bf02e0c619d5fa76649a984a532b8fcab95a",
            "license": "Apache-2.0",
            "disclaimer": (
                "Built on NASA JSC's public open-source iMETRO MuJoCo scene. Mechanical latch, "
                "pin-spring back-out, independent load verification, passive guide collar, and "
                "offline judge are LunArmBench benchmark-defined overlays — not official NASA "
                "DSpARC Mission B hardware CAD or flight qualification."
            ),
        },
        "hero_comparison_video": hero_video_rel,
        "plots": {k: str(Path(v).relative_to(REPO_ROOT)) for k, v in plot_paths.items()},
        "scenarios": summary_scenarios,
        "sysid_sweep": sysid_results,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Complete Versor demo bundle written to {out_dir} in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
