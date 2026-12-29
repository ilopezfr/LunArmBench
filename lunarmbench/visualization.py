"""Multi-camera MuJoCo video compositor, keyframe exporter, and publication plots for LunArmBench."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .physics_env import IMetroConnectorEnv


# Palette (aerospace telemetry slate)
BG_DARK = (11, 17, 30)
PANEL_BG = (19, 28, 46)
BORDER = (46, 62, 92)
TEXT_PRI = (238, 244, 255)
TEXT_MUTED = (148, 163, 184)
ACCENT_CYAN = (56, 189, 248)
ACCENT_GREEN = (34, 197, 94)
ACCENT_AMBER = (245, 158, 11)
ACCENT_RED = (239, 68, 68)
ACCENT_PURPLE = (168, 85, 247)


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    if mono:
        candidates.extend([
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ])
    else:
        candidates.extend([
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ])
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


FONT_TITLE = _load_font(19, bold=True)
FONT_SUB = _load_font(13, bold=False)
FONT_BADGE = _load_font(13, bold=True)
FONT_LABEL = _load_font(11, bold=True)
FONT_VAL = _load_font(19, bold=True, mono=True)
FONT_MONO_SM = _load_font(12, bold=False, mono=True)
FONT_TAG = _load_font(11, bold=True, mono=True)


def _verdict_color(verdict: str) -> Tuple[int, int, int]:
    if verdict in ("VERIFIED_SERVICE", "RECOVERED_VERIFIED_SERVICE"):
        return ACCENT_GREEN
    if verdict == "JUSTIFIED_ESCALATION":
        return ACCENT_AMBER
    if verdict in ("FALSE_COMPLETION", "JAM_OVERLOAD", "UNRECOVERED_FAILURE"):
        return ACCENT_RED
    return ACCENT_CYAN


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int],
    text: str,
    bg: Tuple[int, int, int],
    fg: Tuple[int, int, int] = (255, 255, 255),
    font=FONT_BADGE,
    pad_x: int = 10,
    pad_y: int = 4,
) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = xy
    draw.rounded_rectangle([x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y], radius=6, fill=bg)
    draw.text((x + pad_x, y + pad_y - 1), text, fill=fg, font=font)
    return x + tw + 2 * pad_x


class MultiCamEpisodeRecorder:
    """Captures 30 fps multi-camera MuJoCo frames during an episode and writes a 1280x720 MP4."""

    def __init__(
        self,
        env: IMetroConnectorEnv,
        scenario_title: str,
        capture_every_steps: int = 17,  # 500 Hz / 17 ≈ 29.4 fps
    ):
        self.env = env
        self.scenario_title = scenario_title
        self.capture_every_steps = capture_every_steps
        self._step_i = 0

        self.r_closeup = mujoco.Renderer(env.model, height=540, width=800)
        self.r_sub = mujoco.Renderer(env.model, height=262, width=448)

        self.frames: List[np.ndarray] = []
        self.closeup_frames: List[np.ndarray] = []
        self.frame_meta: List[Dict[str, Any]] = []
        self.hist_t: List[float] = []
        self.hist_d: List[float] = []
        self.hist_f: List[float] = []

    def on_step(
        self,
        env: IMetroConnectorEnv,
        obs: Dict[str, Any],
        truth: Dict[str, Any],
        phase: str,
        declared_status: str,
    ) -> None:
        self._step_i += 1
        if self._step_i % 5 == 0:
            self.hist_t.append(truth["t_s"])
            self.hist_d.append(truth["depth_mm"])
            self.hist_f.append(truth["wrist_force_mag_n"])

        if self._step_i == 1 or (self._step_i % self.capture_every_steps == 0):
            self._capture_frame(truth, obs, phase, declared_status)

    def _capture_frame(
        self,
        truth: Dict[str, Any],
        obs: Dict[str, Any],
        phase: str,
        declared_status: str,
    ) -> None:
        self.r_closeup.update_scene(self.env.data, camera="cam_closeup")
        img_cu = self.r_closeup.render()

        self.r_sub.update_scene(self.env.data, camera="cam_overview")
        img_ov = self.r_sub.render()

        self.r_sub.update_scene(self.env.data, camera="wrist_mounted_camera")
        img_wr = self.r_sub.render()

        self.closeup_frames.append(img_cu.copy())

        canvas = Image.new("RGB", (1280, 720), BG_DARK)
        draw = ImageDraw.Draw(canvas)

        # --- Header bar (0..52) ---
        draw.rectangle([0, 0, 1280, 52], fill=PANEL_BG)
        draw.line([(0, 52), (1280, 52)], fill=BORDER, width=1)
        pill_x1 = _draw_pill(draw, (14, 13), "LunArmBench × NASA iMETRO", (26, 54, 93), ACCENT_CYAN)
        draw.text((pill_x1 + 14, 15), self.scenario_title, fill=TEXT_PRI, font=FONT_TITLE)

        # Phase pill & clock on right
        phase_label = phase.upper().replace("_", " ")
        p_col = ACCENT_AMBER if "SEARCH" in phase_label or "JAM" in phase_label or "BACKOFF" in phase_label else (
            ACCENT_GREEN if "VERIFY" in phase_label or "COMPLETE" in phase_label else (37, 99, 235)
        )
        _draw_pill(draw, (935, 13), phase_label, p_col, (255, 255, 255))
        draw.text((1175, 17), f"t = {truth['t_s']:4.2f} s", fill=TEXT_PRI, font=FONT_MONO_SM)

        # --- Paste 3 MuJoCo camera viewports ---
        # Left closeup: (12, 62) size 800x540
        canvas.paste(Image.fromarray(img_cu), (12, 62))
        draw.rectangle([12, 62, 812, 602], outline=BORDER, width=1)
        _draw_pill(draw, (22, 72), "CAM_CLOSEUP · 3/4 FIXTURE VIEW", (11, 17, 30), TEXT_PRI, font=FONT_TAG, pad_x=8, pad_y=3)
        if self.env.config.use_passive_guide:
            _draw_pill(draw, (558, 72), "PASSIVE ALIGNMENT GUIDE INSTALLED", (161, 98, 7), (255, 255, 255), font=FONT_TAG, pad_x=8, pad_y=3)

        # Right top overview: (822, 62) size 448x262
        canvas.paste(Image.fromarray(img_ov), (822, 62))
        draw.rectangle([822, 62, 1270, 324], outline=BORDER, width=1)
        _draw_pill(draw, (830, 70), "CAM_OVERVIEW · NASA CHONKUR L. RAIL-E", (11, 17, 30), TEXT_PRI, font=FONT_TAG, pad_x=7, pad_y=2)

        # Right bottom wrist camera: (822, 340) size 448x262
        canvas.paste(Image.fromarray(img_wr), (822, 340))
        draw.rectangle([822, 340, 1270, 602], outline=BORDER, width=1)
        _draw_pill(draw, (830, 348), "NASA WRIST REALSENSE · POLICY POV", (11, 17, 30), ACCENT_CYAN, font=FONT_TAG, pad_x=7, pad_y=2)

        # --- Bottom telemetry HUD bar (612..710) ---
        draw.rectangle([12, 612, 1270, 710], fill=PANEL_BG, outline=BORDER, width=1)

        # Metric cards
        def _card(x0: int, w: int, label: str, val: str, sub: str, v_col: Tuple[int, int, int]):
            draw.rectangle([x0, 620, x0 + w, 702], fill=(15, 23, 42), outline=(38, 52, 78), width=1)
            draw.text((x0 + 10, 626), label, fill=TEXT_MUTED, font=FONT_LABEL)
            draw.text((x0 + 10, 646), val, fill=v_col, font=FONT_VAL)
            draw.text((x0 + 10, 678), sub, fill=TEXT_MUTED, font=FONT_MONO_SM)

        d_mm = truth["depth_mm"]
        d_col = ACCENT_GREEN if truth["seated_true"] else (ACCENT_AMBER if d_mm >= 84.0 else TEXT_PRI)
        _card(22, 165, "TRUE DEPTH", f"{d_mm:6.1f} mm", f"Latch >= 98.0 mm", d_col)

        f_n = truth["wrist_force_mag_n"]
        f_col = ACCENT_RED if f_n > 45.0 else (ACCENT_AMBER if f_n > 28.0 else ACCENT_CYAN)
        _card(197, 165, "WRIST FORCE", f"{f_n:5.1f} N", f"Limit: 45.0 N", f_col)

        l_txt = "LOCKED" if truth["latch_engaged"] else ("OPEN/FREE" if not truth["grasp_active"] else "UNLATCHED")
        l_col = ACCENT_GREEN if truth["latch_engaged"] else (ACCENT_RED if (not truth["grasp_active"] and d_mm > 20) else ACCENT_AMBER)
        g_sub = "Grasp: HELD" if truth["grasp_active"] else f"Clear: {truth['gripper_clearance_mm']:.0f} mm"
        _card(372, 168, "LATCH & RELEASE", l_txt, g_sub, l_col)

        p_w = truth["load_power_w"]
        p_col = ACCENT_GREEN if p_w >= 45.0 else (ACCENT_RED if (truth["latch_engaged"] and not truth["upstream_supply_ok"]) else TEXT_MUTED)
        p_sub = "Supply: FAULT" if not truth["upstream_supply_ok"] else ("24V Active" if p_w >= 45.0 else "No Continuity")
        _card(550, 168, "INDEPENDENT LOAD", f"{p_w:5.1f} W", p_sub, p_col)

        # Live mini sparkline box (728..1015)
        sx0, sy0, sx1, sy1 = 728, 620, 1016, 702
        draw.rectangle([sx0, sy0, sx1, sy1], fill=(13, 20, 35), outline=(38, 52, 78), width=1)
        draw.text((sx0 + 8, sy0 + 4), "FORCE (N, cyan) & DEPTH (mm, amber)", fill=TEXT_MUTED, font=FONT_TAG)
        y_lim = sy1 - 8 - int((45.0 / 70.0) * (sy1 - sy0 - 28))
        draw.line([(sx0 + 6, y_lim), (sx1 - 6, y_lim)], fill=(120, 45, 45), width=1)
        if len(self.hist_f) >= 2:
            n_pts = len(self.hist_f)
            f_pts = []
            d_pts = []
            for idx in range(n_pts):
                px = sx0 + 6 + int((idx / max(1, n_pts - 1)) * (sx1 - sx0 - 12))
                fy = sy1 - 8 - int(np.clip(self.hist_f[idx] / 70.0, 0.0, 1.0) * (sy1 - sy0 - 28))
                dy = sy1 - 8 - int(np.clip((self.hist_d[idx] + 20.0) / 135.0, 0.0, 1.0) * (sy1 - sy0 - 28))
                f_pts.append((px, fy))
                d_pts.append((px, dy))
            draw.line(d_pts, fill=ACCENT_AMBER, width=2)
            draw.line(f_pts, fill=ACCENT_CYAN, width=2)

        # Policy Claim box (1026..1260)
        draw.rectangle([1026, 620, 1260, 702], fill=(15, 23, 42), outline=(38, 52, 78), width=1)
        draw.text((1036, 626), "POLICY CLAIM", fill=TEXT_MUTED, font=FONT_LABEL)
        c_col = ACCENT_GREEN if declared_status == "SUCCESS" else (ACCENT_AMBER if "ESCALATE" in declared_status else TEXT_PRI)
        draw.text((1036, 646), declared_status[:21], fill=c_col, font=FONT_BADGE)
        grav_lbl = "Lunar 1/6g" if self.env.config.gravity_profile == "lunar_surface" else "Earth 1g"
        off = self.env.config.lateral_offset_mm
        draw.text((1036, 678), f"{grav_lbl} | ({off[0]:+.1f},{off[1]:+.1f})mm", fill=TEXT_MUTED, font=FONT_MONO_SM)

        self.frames.append(np.asarray(canvas))
        self.frame_meta.append(
            {
                "t_s": round(truth["t_s"], 3),
                "depth_mm": round(truth["depth_mm"], 2),
                "est_depth_mm": round(obs["est_depth_mm"], 2),
                "wrist_force_mag_n": round(truth["wrist_force_mag_n"], 2),
                "axial_force_n": round(truth["axial_force_n"], 2),
                "load_power_w": round(truth["load_power_w"], 1),
                "latch_engaged": bool(truth["latch_engaged"]),
                "grasp_active": bool(truth["grasp_active"]),
                "phase": phase,
                "declared_status": declared_status,
            }
        )

    def stamp_final_verdict_and_save(
        self,
        verdict: Dict[str, Any],
        video_path: Path,
        hold_final_frames: int = 36,
        fps: int = 24,
    ) -> List[Dict[str, Any]]:
        """Stamp the final Naive vs. LunArmBench Independent Judge overlay onto trailing hold frames,
        encode MP4, and return compact base64 JPEG keyframes for interactive web playback."""
        video_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.frames:
            return []

        last_img = Image.fromarray(self.frames[-1].copy())
        draw = ImageDraw.Draw(last_img)
        v_str = verdict["lunarmbench_verdict"]
        n_str = verdict["naive_judge_verdict"]
        v_col = _verdict_color(v_str)

        draw.rounded_rectangle([22, 518, 800, 594], radius=8, fill=(11, 17, 30), outline=v_col, width=2)
        p_end = _draw_pill(draw, (34, 529), f"LUNARMBENCH JUDGE: {v_str}", v_col, (255, 255, 255), font=FONT_BADGE, pad_x=10, pad_y=4)
        naive_col = ACCENT_RED if verdict["naive_false_positive"] else (71, 85, 105)
        naive_lbl = f"NAIVE JUDGE: {n_str}" + (" (FALSE POS!)" if verdict["naive_false_positive"] else "")
        _draw_pill(draw, (max(p_end + 14, 468), 529), naive_lbl, naive_col, (255, 255, 255), font=FONT_BADGE, pad_x=10, pad_y=4)
        ev = verdict["contributing_evidence"][0] if verdict["contributing_evidence"] else ""
        if len(ev) > 96:
            ev = ev[:93] + "..."
        draw.text((34, 568), ev, fill=TEXT_PRI, font=FONT_MONO_SM)

        final_stamped = np.asarray(last_img)
        all_frames = list(self.frames) + [final_stamped] * hold_final_frames

        with imageio.get_writer(str(video_path), fps=fps, codec="libx264", quality=7, macro_block_size=8) as w:
            for fr in all_frames:
                w.append_data(fr)

        # Sample 18 crisp keyframes across the episode (plus the verdict-stamped final frame!)
        n_raw = len(self.frames)
        indices = sorted(set(int(round(i * (n_raw - 1) / 16.0)) for i in range(17)))
        keyframes: List[Dict[str, Any]] = []
        for idx in indices:
            pil_fr = Image.fromarray(self.frames[idx]).resize((576, 324), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            pil_fr.save(buf, format="JPEG", quality=78, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            kf = dict(self.frame_meta[idx])
            kf["img_b64"] = f"data:image/jpeg;base64,{b64}"
            keyframes.append(kf)

        # Add final verdict-stamped frame as the concluding frame
        pil_fin = Image.fromarray(final_stamped).resize((576, 324), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        pil_fin.save(buf, format="JPEG", quality=82, optimize=True)
        b64_fin = base64.b64encode(buf.getvalue()).decode("ascii")
        kf_fin = dict(self.frame_meta[-1])
        kf_fin["phase"] = "verdict"
        kf_fin["img_b64"] = f"data:image/jpeg;base64,{b64_fin}"
        keyframes.append(kf_fin)

        return keyframes

    def close(self) -> None:
        self.r_closeup.close()
        self.r_sub.close()


def render_hero_comparison_video(
    panels: List[Tuple[str, str, List[np.ndarray], List[Dict[str, Any]], Dict[str, Any]]],
    out_path: Path,
    fps: int = 24,
) -> None:
    """Render a 3-column synchronized 1440x560 hero comparison MP4 for Versor presentation.

    panels: list of (column_header, subtitle, closeup_frames, frame_meta, verdict)
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_len = max(len(p[2]) for p in panels)
    col_w = 468
    col_h = 316
    total_w = 1440
    total_h = 560

    out_frames: List[np.ndarray] = []
    for f_i in range(max_len + 40):
        canvas = Image.new("RGB", (total_w, total_h), BG_DARK)
        draw = ImageDraw.Draw(canvas)

        # Top header
        draw.rectangle([0, 0, total_w, 56], fill=PANEL_BG)
        draw.line([(0, 56), (total_w, 56)], fill=BORDER, width=1)
        px1 = _draw_pill(draw, (16, 15), "LunArmBench · NASA iMETRO", (26, 54, 93), ACCENT_CYAN)
        draw.text(
            (px1 + 16, 16),
            "Connector vs. Sensing vs. Policy — Independent Post-Release Verification in MuJoCo",
            fill=TEXT_PRI,
            font=FONT_TITLE,
        )

        for col_idx, (hdr, sub, c_frames, c_meta, verdict) in enumerate(panels):
            x0 = 14 + col_idx * (col_w + 10)
            idx = min(f_i, len(c_frames) - 1)
            finished = f_i >= len(c_frames) - 1
            meta = c_meta[idx]
            v_str = verdict["lunarmbench_verdict"]
            v_col = _verdict_color(v_str)

            # Column title strip
            draw.rectangle([x0, 66, x0 + col_w, 114], fill=PANEL_BG, outline=BORDER, width=1)
            draw.text((x0 + 10, 72), hdr, fill=TEXT_PRI, font=FONT_BADGE)
            draw.text((x0 + 10, 92), sub, fill=TEXT_MUTED, font=FONT_MONO_SM)

            # Camera image
            im = Image.fromarray(c_frames[idx]).resize((col_w, col_h), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, 116))
            draw.rectangle([x0, 116, x0 + col_w, 116 + col_h], outline=v_col if finished else BORDER, width=2 if finished else 1)

            # Bottom metrics panel
            y_bot = 438
            draw.rectangle([x0, y_bot, x0 + col_w, 546], fill=PANEL_BG, outline=BORDER, width=1)
            draw.text(
                (x0 + 10, y_bot + 8),
                f"Depth: {meta['depth_mm']:5.1f} mm   Force: {meta['wrist_force_mag_n']:4.1f} N   Load: {meta['load_power_w']:4.1f} W",
                fill=TEXT_PRI,
                font=FONT_MONO_SM,
            )
            latch_s = "LATCH LOCKED" if meta["latch_engaged"] else ("RELEASED (UNLATCHED)" if not meta["grasp_active"] else "HELD (UNLATCHED)")
            l_col = ACCENT_GREEN if meta["latch_engaged"] else (ACCENT_RED if not meta["grasp_active"] else ACCENT_AMBER)
            draw.text((x0 + 10, y_bot + 30), f"Phase: {meta['phase'].upper()}  |  {latch_s}", fill=l_col, font=FONT_TAG)

            if finished:
                pe = _draw_pill(draw, (x0 + 10, y_bot + 56), f"JUDGE: {v_str}", v_col, (255, 255, 255), font=FONT_BADGE)
                if verdict["naive_false_positive"]:
                    _draw_pill(draw, (pe + 10, y_bot + 56), "NAIVE: FALSE PASS", ACCENT_RED, (255, 255, 255), font=FONT_TAG)
            else:
                _draw_pill(draw, (x0 + 10, y_bot + 56), f"POLICY: {meta['declared_status']}", (37, 99, 235), (255, 255, 255), font=FONT_BADGE)

        out_frames.append(np.asarray(canvas))

    with imageio.get_writer(str(out_path), fps=fps, codec="libx264", quality=7, macro_block_size=8) as w:
        for fr in out_frames:
            w.append_data(fr)


def render_publication_charts(
    scenario_results: List[Dict[str, Any]],
    sysid_results: Dict[str, Any],
    plots_dir: Path,
) -> Dict[str, str]:
    """Generate two high-DPI presentation figures summarizing telemetry & SysID findings."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#0B111E",
            "axes.facecolor": "#111A2E",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#E2E8F0",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "text.color": "#F8FAFC",
            "grid.color": "#1E293B",
            "font.family": "DejaVu Sans",
        }
    )

    by_id = {r["scenario_id"]: r for r in scenario_results}

    # --- Figure 1: Force-vs-Depth Signatures & Post-Release Verification ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=200)
    fig.suptitle(
        "LunArmBench × NASA iMETRO · Contact Force Signatures & Post-Release Service Verification",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    styles = [
        ("S1_nominal_good_mate", "S1 Nominal Good Mate (Verified)", "#22C55E", "-", 2.3),
        ("S2_deceptive_near_seat", "S2 Deceptive Near-Seat (False Completion)", "#EF4444", "--", 2.3),
        ("S3a_misalign_naive_jam", "S3a +10.5mm Naive Jam (Overload)", "#F97316", ":", 2.0),
        ("S3b_misalign_force_guarded_recovery", "S3b +10.5mm Force-Guarded Recovery", "#38BDF8", "-", 2.1),
        ("S3c_misalign_passive_guide_comparator", "S3c +10.5mm Passive Guide Collar", "#EAB308", "-.", 2.1),
    ]
    for sid, lbl, col, ls, lw in styles:
        if sid not in by_id:
            continue
        tel = by_id[sid]["telemetry"]
        # Filter to insertion/contact window
        d = [r["depth_mm"] for r in tel if r["depth_mm"] >= -15.0]
        f = [min(72.0, r["wrist_force_mag_n"]) for r in tel if r["depth_mm"] >= -15.0]
        ax1.plot(d, f, label=lbl, color=col, linestyle=ls, linewidth=lw, alpha=0.95)

    ax1.axhline(45.0, color="#EF4444", linestyle="--", linewidth=1.3, alpha=0.8)
    ax1.text(2.0, 46.5, "Safety Force Limit (45 N)", color="#FCA5A5", fontsize=9, fontweight="bold")
    ax1.axvline(98.0, color="#22C55E", linestyle=":", linewidth=1.3, alpha=0.8)
    ax1.text(98.8, 56.0, "Latch\n98 mm", color="#86EFAC", fontsize=8.5, fontweight="bold")
    ax1.axvline(84.0, color="#F59E0B", linestyle=":", linewidth=1.1, alpha=0.7)
    ax1.text(72.5, 56.0, "Transient\n48 W\n84 mm", color="#FDE68A", fontsize=8)
    ax1.set_xlim(-10, 112)
    ax1.set_ylim(-2, 74)
    ax1.set_xlabel("True Connector Insertion Depth (mm)")
    ax1.set_ylabel("Wrist F/T Force Magnitude (N, clipped at 72 N)")
    ax1.set_title("Insertion Force vs. True Depth (MuJoCo 4.2.0)", fontsize=11, pad=8)
    ax1.grid(True, alpha=0.55)
    ax1.legend(loc="upper left", fontsize=8.2, facecolor="#0F172A", edgecolor="#334155")

    # Right panel: True Depth & Load Power vs Time (S1 vs S2 vs S4)
    ax2_p = ax2.twinx()
    for sid, lbl, col, ls in [
        ("S1_nominal_good_mate", "S1 Depth (Latched 104 mm)", "#22C55E", "-"),
        ("S2_deceptive_near_seat", "S2 Depth (Backs Out -31 mm!)", "#EF4444", "-"),
        ("S4_upstream_supply_fault", "S4 Depth (Latched, Supply Fault)", "#A855F7", ":"),
    ]:
        tel = by_id[sid]["telemetry"]
        t = [r["t_s"] for r in tel]
        d = [r["depth_mm"] for r in tel]
        ax2.plot(t, d, label=lbl, color=col, linestyle=ls, linewidth=2.3)

    # Shaded load power for S2 (transient drop!) and S1 (sustained)
    t_s2 = [r["t_s"] for r in by_id["S2_deceptive_near_seat"]["telemetry"]]
    p_s2 = [r["load_power_w"] for r in by_id["S2_deceptive_near_seat"]["telemetry"]]
    t_s1 = [r["t_s"] for r in by_id["S1_nominal_good_mate"]["telemetry"]]
    p_s1 = [r["load_power_w"] for r in by_id["S1_nominal_good_mate"]["telemetry"]]
    ax2_p.fill_between(t_s1, 0, p_s1, color="#22C55E", alpha=0.14, label="S1 Load Power (48 W sustained)")
    ax2_p.fill_between(t_s2, 0, p_s2, color="#F59E0B", alpha=0.28, label="S2 Transient 48 W -> 0 W on release")

    ax2.axhline(98.0, color="#22C55E", linestyle=":", linewidth=1.1, alpha=0.7)
    ax2.set_xlabel("Episode Time (s)")
    ax2.set_ylabel("True Insertion Depth (mm)")
    ax2_p.set_ylabel("Independent Test Load Power (W)", color="#FDE68A")
    ax2_p.tick_params(axis="y", colors="#FDE68A")
    ax2_p.set_ylim(-3, 62)
    ax2.set_ylim(-120, 122)
    ax2.set_title("Why Release Verification Catches False Completions (S1 vs S2 vs S4)", fontsize=11, pad=8)
    ax2.grid(True, alpha=0.55)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_p.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.0, facecolor="#0F172A", edgecolor="#334155")

    p1 = plots_dir / "force_vs_depth_signatures.png"
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(p1)
    plt.close(fig)

    # --- Figure 2: 6-Scenario Scorecard + Versor Real2Sim SysID Impact ---
    fig2, (bx1, bx2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=200)
    fig2.suptitle(
        "Versor Decision Evidence · Benchmark Scorecard & Real2Sim SysID Calibration Impact",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    short_map = {
        "S1_nominal_good_mate": "S1 · Nominal Good Mate",
        "S2_deceptive_near_seat": "S2 · Deceptive Near-Seat",
        "S3a_misalign_naive_jam": "S3a · +10.5mm Naive Jam",
        "S3b_misalign_force_guarded_recovery": "S3b · +10.5mm Guarded",
        "S3c_misalign_passive_guide_comparator": "S3c · +10.5mm Passive Guide",
        "S4_upstream_supply_fault": "S4 · Upstream Supply Fault",
    }
    labels = [short_map.get(r["scenario_id"], r["scenario_id"]) for r in scenario_results]
    peaks = [min(110.0, r["verdict"]["metrics"]["peak_force_n"]) for r in scenario_results]
    v_cols = [
        "#22C55E" if r["verdict"]["lunarmbench_verdict"] in ("VERIFIED_SERVICE", "RECOVERED_VERIFIED_SERVICE")
        else ("#F59E0B" if r["verdict"]["lunarmbench_verdict"] == "JUSTIFIED_ESCALATION" else "#EF4444")
        for r in scenario_results
    ]
    y_pos = np.arange(len(labels))
    bars = bx1.barh(y_pos, peaks, color=v_cols, alpha=0.88, height=0.58)
    bx1.axvline(45.0, color="#EF4444", linestyle="--", linewidth=1.4)
    bx1.text(47.0, len(labels) - 0.52, "45 N Limit", color="#FCA5A5", fontsize=9, fontweight="bold")
    bx1.set_yticks(y_pos)
    bx1.set_yticklabels(labels, fontsize=8.8)
    bx1.invert_yaxis()
    bx1.set_xlim(0, 198)
    bx1.set_xlabel("Peak Wrist Force (N; S3a bar clipped at 110 N)")
    bx1.set_title("6-Scenario Verdicts & Safety Envelope", fontsize=11, pad=8)
    bx1.grid(True, axis="x", alpha=0.45)

    for idx, (bar, r) in enumerate(zip(bars, scenario_results)):
        v = r["verdict"]
        pk_real = v["metrics"]["peak_force_n"]
        tag = v["lunarmbench_verdict"]
        if v["naive_false_positive"]:
            tag += " [Naive: FALSE PASS]"
        bx1.text(bar.get_width() + 2.5, bar.get_y() + bar.get_height() / 2.0, f"{pk_real:.1f}N · {tag}", va="center", fontsize=7.6, color="#F8FAFC", fontweight="bold")

    # Right panel: SysID False-Pass Rate & Sim-to-Target Agreement (Earth 1g vs Lunar 1/6 g)
    s_ov = sysid_results["summary_overall"]
    s_1g = sysid_results["summary_earth_1g"]
    s_ln = sysid_results["summary_lunar_1_6g"]

    cats = ["Overall\n(16 trials)", "Earth 1g\n(8 trials)", "Lunar 1/6 g\n(8 trials)"]
    uncal_fp = [s_ov["uncalibrated_false_pass_rate"] * 100, s_1g["uncalibrated_false_pass_rate"] * 100, s_ln["uncalibrated_false_pass_rate"] * 100]
    cal_fp = [s_ov["sysid_false_pass_rate"] * 100, s_1g["sysid_false_pass_rate"] * 100, s_ln["sysid_false_pass_rate"] * 100]
    uncal_ag = [s_ov["uncalibrated_agreement_rate"] * 100, s_1g["uncalibrated_agreement_rate"] * 100, s_ln["uncalibrated_agreement_rate"] * 100]
    cal_ag = [s_ov["sysid_agreement_rate"] * 100, s_1g["sysid_agreement_rate"] * 100, s_ln["sysid_agreement_rate"] * 100]

    x = np.arange(len(cats))
    w = 0.19
    b1 = bx2.bar(x - 1.5 * w, uncal_fp, width=w, color="#EF4444", label="Uncalibrated False-Pass %")
    b2 = bx2.bar(x - 0.5 * w, cal_fp, width=w, color="#F59E0B", label="SysID-Calibrated False-Pass %")
    b3 = bx2.bar(x + 0.5 * w, uncal_ag, width=w, color="#64748B", label="Uncalibrated Agreement %")
    b4 = bx2.bar(x + 1.5 * w, cal_ag, width=w, color="#22C55E", label="SysID-Calibrated Agreement %")

    for bars_grp in (b1, b2, b3, b4):
        for b in bars_grp:
            h = b.get_height()
            bx2.text(b.get_x() + b.get_width() / 2.0, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    bx2.set_xticks(x)
    bx2.set_xticklabels(cats, fontsize=9.5)
    bx2.set_ylim(0, 118)
    bx2.set_ylabel("Rate (%)")
    bx2.set_title("Real2Sim SysID Impact Across Gravity Profiles", fontsize=11, pad=8)
    bx2.grid(True, axis="y", alpha=0.45)
    bx2.legend(loc="upper right", fontsize=8.0, facecolor="#0F172A", edgecolor="#334155", ncol=2)

    p2 = plots_dir / "versor_scorecard_and_sysid.png"
    fig2.tight_layout(rect=[0, 0, 1, 0.94])
    fig2.savefig(p2)
    plt.close(fig2)

    return {"force_vs_depth_signatures": str(p1), "versor_scorecard_and_sysid": str(p2)}
