"""Creative telemetry engine: pacing, clean-shot sharpness & motion, HEX color palettes,
grade tokens, movie_barcode.jpg, audio energy curve, FFT BPM & cut-to-beat alignment."""

from __future__ import annotations

import math
import statistics
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .media import format_time, local_ffmpeg_input


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:  # noqa: S112
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def sample_video_stream(
    ffmpeg: str,
    video_path: Path,
    src_width: int,
    src_height: int,
    duration: float,
    *,
    local_start: float | None = None,
    local_end: float | None = None,
    abs_origin: float = 0.0,
    target_width: int = 160,
    target_fps: float = 4.0,
    max_samples: int = 600,
    crop_filter: str | None = None,
    ffmpeg_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode a lightweight low-res RGB24 stream via ffmpeg into a numpy array `(N, H, W, 3)`."""
    if src_width <= 0 or src_height <= 0 or duration <= 0:
        return np.empty(0, dtype=np.float64), np.empty((0, 0, 0, 3), dtype=np.uint8)

    local_s = local_start or 0.0
    span = (local_end - local_s) if local_end is not None else max(0.1, duration - local_s)
    if span <= 0:
        return np.empty(0, dtype=np.float64), np.empty((0, 0, 0, 3), dtype=np.uint8)

    eff_fps = min(target_fps, max(0.5, max_samples / max(span, 0.1)))
    w = max(16, (min(target_width, src_width) // 2) * 2)
    h = max(16, (int(round(src_height * (w / src_width))) // 2) * 2)

    vf_parts = [f"fps={eff_fps:.6f}"]
    if crop_filter:
        vf_parts.append(crop_filter)
    vf_parts.append(f"scale={w}:{h}:flags=fast_bilinear")

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-threads", str(ffmpeg_threads)]
    if local_start is not None:
        cmd.extend(["-ss", f"{local_start:.3f}"])
    cmd.extend(local_ffmpeg_input(video_path))
    if local_end is not None:
        cmd.extend(["-t", f"{span:.3f}"])
    cmd.extend([
        "-vf",
        ",".join(vf_parts),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ])
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        return np.empty(0, dtype=np.float64), np.empty((0, h, w, 3), dtype=np.uint8)

    frame_bytes = w * h * 3
    n_frames = len(proc.stdout) // frame_bytes
    if n_frames == 0:
        return np.empty(0, dtype=np.float64), np.empty((0, h, w, 3), dtype=np.uint8)

    arr = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape((n_frames, h, w, 3))
    timestamps = abs_origin + (np.arange(n_frames, dtype=np.float64) + 0.5) / eff_fps
    timestamps = np.clip(timestamps, abs_origin, abs_origin + span)
    return timestamps, arr


def frame_sharpness(rgb: np.ndarray) -> float:
    """Estimate visual sharpness via discrete 2D Laplacian variance on luminance."""
    if rgb.ndim != 3 or rgb.shape[0] < 3 or rgb.shape[1] < 3:
        return 0.0
    y = (
        0.299 * rgb[:, :, 0].astype(np.float32)
        + 0.587 * rgb[:, :, 1].astype(np.float32)
        + 0.114 * rgb[:, :, 2].astype(np.float32)
    )
    lap = -4.0 * y[1:-1, 1:-1] + y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:]
    return float(np.var(lap))


def classify_motion(score: float | None) -> str:
    if score is None:
        return "brief"
    if score < 3.0:
        return "static"
    if score < 10.0:
        return "subtle"
    if score < 25.0:
        return "pan"
    return "high-motion"


def default_smart_budget(duration: float) -> int:
    """Choose a sensible vision-LLM frame budget from video duration when --budget is omitted."""
    if duration <= 30.0:
        return 16
    if duration <= 120.0:
        return 24
    if duration <= 900.0:
        return 32
    return 48


def select_budgeted_shots(
    sample_timestamps: np.ndarray,
    sample_frames: np.ndarray,
    *,
    budget: int,
    span_start: float,
    span_end: float,
    chapters: list[dict] | None = None,
    heatmap_peaks: list[dict] | None = None,
    sponsor_segments: list[dict] | None = None,
) -> list[dict]:
    """Select up to `budget` high-information shot intervals & representative frames across a video.

    Combines:
      1. Opening hook anchor
      2. Chapter starts & YouTube Most-Replayed heatmap peaks (when present)
      3. Top visual transition peaks (RGB delta + luma histogram delta)
      4. Temporal gap-filling so long static spans still get coverage
    Then picks the sharpest settled frame inside each resulting interval.
    """
    n = len(sample_timestamps)
    target = max(1, int(budget))
    span = max(0.1, span_end - span_start)

    if n == 0 or sample_frames.shape[0] != n:
        # Uniform fallback if stream sampling yielded no frames
        pts = np.linspace(span_start, span_end, min(target, max(1, int(round(span)) + 1)), endpoint=False)
        out: list[dict] = []
        for idx, t in enumerate(pts):
            t_end = float(pts[idx + 1]) if idx + 1 < len(pts) else span_end
            out.append({
                "shot_start_seconds": round(float(t), 3),
                "shot_end_seconds": round(t_end, 3),
                "selected_seconds": round(0.5 * (float(t) + t_end), 3),
                "selection_reason": "hook" if idx == 0 else "gap_fill",
                "sharpness": None,
                "motion_score": None,
                "motion_label": "brief",
                "palette": [],
            })
        return out

    # Compute combined consecutive visual change score (RGB mean abs diff + 16-bin luma hist L1 diff)
    f32 = sample_frames.astype(np.float32)
    luma = 0.299 * f32[..., 0] + 0.587 * f32[..., 1] + 0.114 * f32[..., 2]
    change_scores = np.zeros(n, dtype=np.float32)
    if n >= 2:
        rgb_diff = np.abs(f32[1:] - f32[:-1]).mean(axis=(1, 2, 3))
        # Normalized 16-bin luminance histogram delta per frame
        bins = np.clip((luma / 16.0).astype(np.int32), 0, 15).reshape(n, -1)
        hists = np.zeros((n, 16), dtype=np.float32)
        for i in range(n):
            hists[i] = np.bincount(bins[i], minlength=16)
        hists /= max(1.0, float(bins.shape[1]))
        hist_diff = np.abs(hists[1:] - hists[:-1]).sum(axis=1) * 50.0
        change_scores[1:] = rgb_diff + hist_diff

    min_sep = max(0.25, min(1.5, span / (target * 2.2)))

    # Maintain cut anchors as list of (timestamp, reason, priority)
    anchors: list[tuple[float, str]] = [(span_start, "hook")]

    def _in_sponsor(ts: float) -> bool:
        return any(
            float(seg.get("start_seconds", 0.0)) <= ts < float(seg.get("end_seconds", 0.0))
            for seg in (sponsor_segments or [])
        )

    def _try_add_anchor(ts: float, reason: str, sep: float = min_sep, skip_sponsor: bool = True) -> bool:
        if len(anchors) >= target:
            return False
        if not (span_start <= ts < span_end):
            return False
        if skip_sponsor and _in_sponsor(ts):
            return False
        if any(abs(ts - existing_t) < sep for existing_t, _ in anchors):
            return False
        anchors.append((ts, reason))
        return True

    # 1. Anchor YouTube chapter starts (up to ~40% of budget so chapters never crowd out visuals)
    chapter_cap = max(1, int(target * 0.4))
    added_ch = 0
    for ch in chapters or []:
        if added_ch >= chapter_cap:
            break
        ts = float(ch.get("start_seconds", 0.0))
        if _try_add_anchor(ts, "chapter", sep=max(min_sep, 1.0)):
            added_ch += 1

    # 2. Anchor YouTube Most-Replayed heatmap peaks (up to 5 peaks)
    for pk in (heatmap_peaks or [])[:5]:
        ts = float(pk.get("start_seconds", 0.0))
        _try_add_anchor(ts, "heatmap_peak", sep=max(min_sep, 1.0))

    # 3. Rank visual change local maxima (strongest cuts / transitions first)
    scene_slots = max(0, target - len(anchors))
    # Reserve ~25% of remaining slots for temporal gap-filling when budget >= 8
    max_scene_adds = max(1, int(round(scene_slots * 0.78))) if target >= 8 else scene_slots
    peak_candidates: list[tuple[float, float]] = []
    threshold_floor = max(4.0, float(np.percentile(change_scores, 65))) if n >= 3 else 4.0
    for i in range(1, n):
        sc = float(change_scores[i])
        if sc < threshold_floor:
            continue
        left_ok = sc >= float(change_scores[i - 1])
        right_ok = (i == n - 1) or (sc >= float(change_scores[i + 1]))
        if left_ok and right_ok:
            peak_candidates.append((sc, float(sample_timestamps[i])))

    peak_candidates.sort(key=lambda item: item[0], reverse=True)
    added_scenes = 0
    for _score, ts in peak_candidates:
        if added_scenes >= max_scene_adds or len(anchors) >= target:
            break
        if _try_add_anchor(ts, "scene_peak", sep=min_sep):
            added_scenes += 1

    # 4. Fill widest temporal gaps until we reach target budget (or gaps shrink below min_sep * 2)
    while len(anchors) < target:
        anchors.sort(key=lambda item: item[0])
        widest_gap = 0.0
        widest_mid = None
        for idx, (t_a, _r) in enumerate(anchors):
            t_b = anchors[idx + 1][0] if idx + 1 < len(anchors) else span_end
            gap = t_b - t_a
            if gap > widest_gap:
                widest_gap = gap
                widest_mid = 0.5 * (t_a + t_b)
        if widest_mid is None or widest_gap < max(0.5, min_sep * 1.6):
            break
        if not _try_add_anchor(widest_mid, "gap_fill", sep=min_sep * 0.8):
            break

    anchors.sort(key=lambda item: item[0])
    anchors = anchors[:target]

    shot_bounds: list[tuple[float, float]] = []
    reasons: list[str] = []
    for idx, (s_start, reason) in enumerate(anchors):
        s_end = anchors[idx + 1][0] if idx + 1 < len(anchors) else max(span_end, s_start)
        shot_bounds.append((round(s_start, 3), round(s_end, 3)))
        reasons.append(reason)

    # Keep the opening "hook" frame anchored inside the actual opening hook window (first 5s)
    # so long intros before the first chapter/cut don't drift frame #0001 to 00:20+ or 00:58+.
    visual_bounds = [
        (s_start, round(min(s_end, s_start + 5.0), 3))
        if (idx == 0 and reason == "hook" and (s_end - s_start) > 6.0)
        else (s_start, s_end)
        for idx, ((s_start, s_end), reason) in enumerate(zip(shot_bounds, reasons, strict=True))
    ]
    visual_metrics = analyze_shots_visual(
        visual_bounds,
        sample_timestamps,
        sample_frames,
        shot_frame_mode="sharpest",
    )

    plan: list[dict] = []
    for (s_start, s_end), reason, metrics in zip(shot_bounds, reasons, visual_metrics, strict=True):
        plan.append({
            "shot_start_seconds": s_start,
            "shot_end_seconds": s_end,
            "selection_reason": reason,
            **metrics,
        })
    return plan


def analyze_shots_visual(
    shot_bounds: list[tuple[float, float]],
    sample_timestamps: np.ndarray,
    sample_frames: np.ndarray,
    shot_frame_mode: str = "sharpest",
) -> list[dict]:
    """For each shot interval, select a clean settled frame timestamp, compute motion intensity,
    and extract top per-shot HEX color swatches."""
    results: list[dict] = []
    has_samples = len(sample_timestamps) > 0 and sample_frames.shape[0] == len(sample_timestamps)

    for s_start, s_end in shot_bounds:
        dur = max(0.0, s_end - s_start)
        midpoint = round(s_start + 0.5 * dur, 3)

        if not has_samples:
            chosen_ts = s_start if shot_frame_mode == "cut" else midpoint
            results.append({
                "selected_seconds": round(chosen_ts, 3),
                "sharpness": None,
                "motion_score": None,
                "motion_label": "brief",
                "palette": [],
            })
            continue

        idxs = np.where((sample_timestamps >= s_start) & (sample_timestamps < s_end))[0]
        if len(idxs) == 0:
            # Ultra-short shot: grab closest sample to midpoint for color only
            nearest = int(np.argmin(np.abs(sample_timestamps - midpoint)))
            chosen_ts = s_start if shot_frame_mode == "cut" else midpoint
            palette = extract_palette_from_rgb(sample_frames[nearest], n_colors=3)
            results.append({
                "selected_seconds": round(chosen_ts, 3),
                "sharpness": round(frame_sharpness(sample_frames[nearest]), 1),
                "motion_score": None,
                "motion_label": "brief",
                "palette": palette,
            })
            continue

        # Trim boundary samples on shots >= 0.6s to avoid residual dissolves/flash frames
        interior_idxs = idxs
        if len(idxs) >= 3 and dur >= 0.6:
            margin = min(0.15, dur * 0.12)
            trimmed = idxs[
                (sample_timestamps[idxs] >= s_start + margin)
                & (sample_timestamps[idxs] <= s_end - margin)
            ]
            if len(trimmed) > 0:
                interior_idxs = trimmed

        # Pick clean frame timestamp
        if shot_frame_mode == "cut":
            chosen_ts = s_start
            rep_idx = int(interior_idxs[0])
            rep_sharp = frame_sharpness(sample_frames[rep_idx])
        elif shot_frame_mode == "midpoint":
            chosen_ts = midpoint
            rep_idx = int(interior_idxs[int(np.argmin(np.abs(sample_timestamps[interior_idxs] - midpoint)))])
            rep_sharp = frame_sharpness(sample_frames[rep_idx])
        else:
            # "sharpest" — prefer non-black frames with highest Laplacian edge sharpness
            best_key = (-1, -1.0)
            rep_idx = int(interior_idxs[0])
            rep_sharp = 0.0
            for cand in interior_idxs:
                fr = sample_frames[int(cand)]
                sharp = frame_sharpness(fr)
                non_black = 1 if float(fr.mean()) >= 10.0 else 0
                key = (non_black, sharp)
                if key > best_key:
                    best_key = key
                    rep_idx = int(cand)
                    rep_sharp = sharp
            chosen_ts = float(sample_timestamps[rep_idx])

        # Compute motion intensity across consecutive samples inside this shot
        if len(interior_idxs) >= 2:
            sub = sample_frames[interior_idxs].astype(np.float32)
            mean_diff = float(np.abs(sub[1:] - sub[:-1]).mean())
            motion_score = round(min(100.0, mean_diff * 2.5), 1)
        elif len(idxs) >= 2:
            sub = sample_frames[idxs].astype(np.float32)
            mean_diff = float(np.abs(sub[1:] - sub[:-1]).mean())
            motion_score = round(min(100.0, mean_diff * 2.5), 1)
        else:
            motion_score = None

        palette = extract_palette_from_rgb(sample_frames[rep_idx], n_colors=3)
        results.append({
            "selected_seconds": round(chosen_ts, 3),
            "sharpness": round(rep_sharp, 1),
            "motion_score": motion_score,
            "motion_label": classify_motion(motion_score),
            "palette": palette,
        })

    return results


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{r:02X}{g:02X}{b:02X}"


def _rgb_dist(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def extract_palette_from_rgb(
    rgb: np.ndarray,
    n_colors: int = 6,
    min_dist: float = 38.0,
) -> list[dict]:
    """Extract top distinct dominant HEX color swatches using Pillow median-cut quantization."""
    if rgb.size == 0:
        return []

    if rgb.ndim == 4:
        # Stack of frames (N, H, W, 3): subsample pixels directly (no bilinear edge muddying)
        n = rgb.shape[0]
        if n > 24:
            rgb = rgb[np.linspace(0, n - 1, 24, dtype=int)]
        pixels = rgb[:, ::2, ::2, :].reshape(-1, 3)
        max_px = 40_000
        if pixels.shape[0] > max_px:
            step = max(1, pixels.shape[0] // max_px)
            pixels = pixels[::step]
        side = max(1, int(math.isqrt(pixels.shape[0])))
        img = Image.fromarray(pixels[: side * side].reshape(side, side, 3), mode="RGB")
    elif rgb.ndim == 3:
        img = Image.fromarray(rgb, mode="RGB")
        if img.width > 160 or img.height > 160:
            img.thumbnail((160, 160), Image.Resampling.NEAREST)
    else:
        return []

    quantized = img.quantize(colors=24, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    raw_palette = quantized.getpalette() or []
    counts = quantized.getcolors(maxcolors=256) or []
    total_px = sum(c for c, _ in counts)
    if total_px <= 0:
        return []

    counts.sort(key=lambda item: item[0], reverse=True)
    picked: list[tuple[tuple[int, int, int], int]] = []
    for count, pal_idx in counts:
        base = pal_idx * 3
        if base + 2 >= len(raw_palette):
            continue
        col = (raw_palette[base], raw_palette[base + 1], raw_palette[base + 2])
        if all(_rgb_dist(col, existing) >= min_dist for existing, _ in picked):
            picked.append((col, count))
            if len(picked) >= n_colors:
                break

    if not picked:
        return []

    # Normalize percentages over picked swatches or full image (report % of full image for honesty)
    return [
        {
            "hex": _rgb_to_hex(col[0], col[1], col[2]),
            "pct": round((count / total_px) * 100.0, 1),
            "rgb": [col[0], col[1], col[2]],
        }
        for col, count in picked
    ]


def compute_grade_tokens(frames_rgb: np.ndarray) -> dict:
    """Compute objective color-grade tokens (brightness, contrast, saturation, warmth)."""
    if frames_rgb.size == 0:
        return {}

    arr = frames_rgb
    if arr.ndim == 4 and arr.shape[0] > 48:
        arr = arr[np.linspace(0, arr.shape[0] - 1, 48, dtype=int)]
    f = arr.astype(np.float32)

    r = f[..., 0]
    g = f[..., 1]
    b = f[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    brightness = round(float(luma.mean() / 2.55), 1)
    p5, p95 = np.percentile(luma, [5, 95])
    contrast = round(float((p95 - p5) / 2.55), 1)
    contrast_label = "low" if contrast < 30.0 else ("medium" if contrast < 65.0 else "high")

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = np.where(cmax > 1.0, (cmax - cmin) / np.maximum(cmax, 1.0), 0.0)
    saturation = round(float(sat.mean() * 100.0), 1)
    saturation_label = "muted" if saturation < 20.0 else ("balanced" if saturation < 48.0 else "vivid")

    warmth = round(float((r.mean() - b.mean()) / 2.55), 1)
    warmth_label = "warm" if warmth > 6.0 else ("cool" if warmth < -6.0 else "neutral")

    return {
        "brightness": brightness,
        "contrast": contrast,
        "contrast_label": contrast_label,
        "saturation": saturation,
        "saturation_label": saturation_label,
        "warmth": warmth,
        "warmth_label": warmth_label,
    }


def render_movie_barcode(
    frames_rgb: np.ndarray,
    palette: list[dict],
    duration: float,
    out_path: Path,
    *,
    width: int = 1200,
    bar_height: int = 140,
    abs_origin: float = 0.0,
) -> Path | None:
    """Render a museum-grade movie_barcode.jpg with vertical frame color profiles + HEX swatches."""
    if frames_rgb.size == 0 or frames_rgb.ndim != 4 or frames_rgb.shape[0] == 0:
        return None

    # Average each frame horizontally -> (N, H, 3), transpose to (H, N, 3)
    # Resize crisply along time axis (NEAREST) so cut boundaries stay sharp, smooth vertically (BILINEAR)
    profile = frames_rgb.mean(axis=2).astype(np.uint8)
    profile_img = Image.fromarray(np.transpose(profile, (1, 0, 2)), mode="RGB")
    barcode = profile_img.resize((width, profile_img.height), Image.Resampling.NEAREST).resize(
        (width, bar_height), Image.Resampling.BILINEAR
    )

    pad = 16
    footer_h = 68
    canvas_w = width + 2 * pad
    canvas_h = bar_height + 2 * pad + footer_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 17, 21))
    canvas.paste(barcode, (pad, pad))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([pad - 1, pad - 1, pad + width, pad + bar_height], outline=(48, 54, 66), width=1)

    font_sm = _load_font(12)
    font_xs = _load_font(11)

    # Timeline ticks under barcode
    tick_y = pad + bar_height + 6
    tick_count = 5
    for idx in range(tick_count):
        frac = idx / (tick_count - 1)
        x = int(round(pad + frac * width))
        ts = abs_origin + frac * max(0.0, duration)
        label = format_time(ts, include_ms=False)
        draw.line([(x, pad + bar_height), (x, pad + bar_height + 5)], fill=(110, 120, 138), width=1)
        bbox = draw.textbbox((0, 0), label, font=font_xs)
        tw = bbox[2] - bbox[0]
        tx = max(pad, min(pad + width - tw, x - tw // 2))
        draw.text((tx, tick_y), label, fill=(165, 175, 192), font=font_xs)

    # Global HEX swatch strip in lower footer
    swatch_y = tick_y + 24
    sx = pad
    for sw in palette[:8]:
        rgb_t = tuple(int(v) for v in sw["rgb"])
        hex_code = sw["hex"]
        pct = sw["pct"]
        chip_w = 18
        chip_h = 18
        draw.rounded_rectangle([sx, swatch_y, sx + chip_w, swatch_y + chip_h], radius=4, fill=rgb_t, outline=(70, 76, 90))
        text = f"{hex_code} {pct:.0f}%"
        draw.text((sx + chip_w + 6, swatch_y + 2), text, fill=(226, 232, 240), font=font_sm)
        bbox = draw.textbbox((0, 0), text, font=font_sm)
        sx += chip_w + (bbox[2] - bbox[0]) + 22
        if sx > canvas_w - pad - 90:
            break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92)
    return out_path


def _decode_audio_pcm(
    ffmpeg: str,
    video_path: Path,
    *,
    sample_rate: int = 16000,
    local_start: float | None = None,
    local_end: float | None = None,
    ffmpeg_threads: int = 0,
) -> np.ndarray:
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-threads", str(ffmpeg_threads)]
    if local_start is not None:
        cmd.extend(["-ss", f"{local_start:.3f}"])
    cmd.extend(local_ffmpeg_input(video_path))
    if local_end is not None:
        span = local_end - (local_start or 0.0)
        if span > 0:
            cmd.extend(["-t", f"{span:.3f}"])
    cmd.extend(["-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"])
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or len(proc.stdout) < 4:
        return np.empty(0, dtype=np.float32)
    usable = (len(proc.stdout) // 4) * 4
    return np.frombuffer(proc.stdout[:usable], dtype=np.float32).copy()


def _estimate_bpm_and_beats(
    flux: np.ndarray,
    onset_fps: float,
    abs_origin: float,
    duration: float,
) -> tuple[float | None, str, np.ndarray, np.ndarray]:
    """Compute onset peaks, estimated BPM (60-180), confidence, and phase-aligned beat grid."""
    n = len(flux)
    if n < 16 or float(flux.max()) <= 1e-6:
        return None, "none", np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    norm_flux = flux / float(flux.max())

    # Adaptive moving-window peak picking for audio onsets
    win = max(5, int(round(0.45 * onset_fps)))
    kernel = np.ones(win, dtype=np.float32) / win
    local_mean = np.convolve(norm_flux, kernel, mode="same")
    local_sq = np.convolve(norm_flux * norm_flux, kernel, mode="same")
    local_std = np.sqrt(np.maximum(0.0, local_sq - local_mean * local_mean))
    thresh = np.maximum(0.14, local_mean + 1.15 * local_std)

    min_sep = max(2, int(round(0.12 * onset_fps)))
    onset_indices: list[int] = []
    for i in range(1, n - 1):
        val = float(norm_flux[i])
        if val >= float(thresh[i]) and val >= float(norm_flux[i - 1]) and val >= float(norm_flux[i + 1]):
            if not onset_indices or (i - onset_indices[-1]) >= min_sep:
                onset_indices.append(i)
            elif val > float(norm_flux[onset_indices[-1]]):
                onset_indices[-1] = i

    onset_times = abs_origin + np.array(onset_indices, dtype=np.float64) / onset_fps

    if duration < 3.0 or n < int(onset_fps * 2.5):
        return None, "low", onset_times, onset_times

    # FFT autocorrelation of zero-mean onset strength envelope
    centered = norm_flux - float(norm_flux.mean())
    fft_len = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(centered, n=fft_len)
    ac = np.fft.irfft(spec * np.conj(spec), n=fft_len)[:n]
    if ac[0] <= 1e-8:
        return None, "none", onset_times, onset_times
    ac = ac / ac[0]

    lag_min = max(1, int(round(onset_fps * 60.0 / 180.0)))
    lag_max = min(n - 2, int(round(onset_fps * 60.0 / 60.0)))
    if lag_max <= lag_min:
        return None, "low", onset_times, onset_times

    lags = np.arange(lag_min, lag_max + 1)
    bpms = (onset_fps * 60.0) / lags
    # Gentle tempo prior around 120 BPM + harmonic reinforcement at 2x lag
    prior = np.exp(-0.5 * ((bpms - 120.0) / 48.0) ** 2)
    scores = np.zeros_like(bpms, dtype=np.float64)
    for idx, lag in enumerate(lags):
        base = float(ac[lag])
        harm = float(ac[2 * lag]) if 2 * lag < n else 0.0
        scores[idx] = (max(0.0, base) + 0.35 * max(0.0, harm)) * (0.75 + 0.25 * float(prior[idx]))

    best_i = int(np.argmax(scores))
    best_lag = int(lags[best_i])
    raw_strength = float(ac[best_lag])

    # Parabolic interpolation around best_lag on raw autocorrelation
    refined_lag = float(best_lag)
    if 1 <= best_lag < n - 1:
        y0, y1, y2 = float(ac[best_lag - 1]), float(ac[best_lag]), float(ac[best_lag + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-9:
            delta = 0.5 * (y0 - y2) / denom
            if -0.5 <= delta <= 0.5:
                refined_lag = best_lag + delta

    est_bpm = round(float((onset_fps * 60.0) / refined_lag), 1)

    if raw_strength >= 0.24:
        confidence = "high"
    elif raw_strength >= 0.12:
        confidence = "medium"
    elif raw_strength >= 0.06:
        confidence = "low"
    else:
        return None, "none", onset_times, onset_times

    # Build phase-aligned beat grid maximizing onset energy along beat intervals
    period_frames = refined_lag
    phase_steps = max(8, int(round(period_frames)))
    best_phase = 0.0
    best_phase_score = -1.0
    for step in range(phase_steps):
        phase = (step / phase_steps) * period_frames
        grid_idx = np.round(np.arange(phase, n, period_frames)).astype(int)
        grid_idx = grid_idx[(grid_idx >= 0) & (grid_idx < n)]
        if len(grid_idx) == 0:
            continue
        # Allow +/- 1 frame tolerance around grid points
        score = 0.0
        for g in grid_idx:
            lo = max(0, g - 1)
            hi = min(n, g + 2)
            score += float(norm_flux[lo:hi].max())
        if score > best_phase_score:
            best_phase_score = score
            best_phase = phase

    beat_frames = np.arange(best_phase, n, period_frames)
    beat_times = abs_origin + beat_frames / onset_fps
    return est_bpm, confidence, onset_times, beat_times


def analyze_audio_and_beats(
    ffmpeg: str,
    video_path: Path,
    cut_timestamps: list[float] | None = None,
    *,
    local_start: float | None = None,
    local_end: float | None = None,
    abs_origin: float = 0.0,
    beat_tolerance_ms: float = 80.0,
    ffmpeg_threads: int = 0,
) -> dict | None:
    """Compute audio energy curve, loudness/silence stats, estimated BPM, and cut-to-beat alignment %."""
    sr = 16000
    samples = _decode_audio_pcm(
        ffmpeg,
        video_path,
        sample_rate=sr,
        local_start=local_start,
        local_end=local_end,
        ffmpeg_threads=ffmpeg_threads,
    )
    if samples.size < 1024:
        return None

    duration = float(samples.size) / sr

    # 1. RMS energy curve (50ms hops) + loudness & silence ratio
    rms_hop = 800  # 50ms at 16kHz
    n_rms = max(1, samples.size // rms_hop)
    trimmed = samples[: n_rms * rms_hop].reshape(n_rms, rms_hop)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(rms + 1e-9)

    peak_amp = float(np.max(np.abs(samples)))
    peak_dbfs = round(float(20.0 * math.log10(max(peak_amp, 1e-9))), 1)
    overall_rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
    avg_dbfs = round(float(20.0 * math.log10(max(overall_rms, 1e-9))), 1)
    silence_ratio = round(float(np.mean(rms_db < -40.0)), 3)

    max_rms = float(rms.max())
    norm_rms = (rms / max_rms) if max_rms > 1e-7 else np.zeros_like(rms)

    # Downsample energy curve to <= 200 points for compact JSON & waveform rendering
    target_pts = min(200, len(norm_rms))
    if len(norm_rms) > target_pts:
        bins = np.array_split(norm_rms, target_pts)
        curve = [round(float(b.mean()), 3) for b in bins]
    else:
        curve = [round(float(v), 3) for v in norm_rms]

    # 2. Spectral-flux onset envelope via STFT
    n_fft = 1024
    hop = 256
    onset_fps = sr / hop  # 62.5 Hz
    if samples.size >= n_fft + hop:
        win = np.hanning(n_fft).astype(np.float32)
        frames = np.lib.stride_tricks.sliding_window_view(samples, n_fft)[::hop]
        mag = np.abs(np.fft.rfft(frames * win, axis=1))
        log_mag = np.log1p(10.0 * mag)
        diff = np.diff(log_mag, axis=0)
        flux = np.concatenate([[0.0], np.maximum(0.0, diff).sum(axis=1)])
        est_bpm, confidence, onset_times, beat_times = _estimate_bpm_and_beats(
            flux, onset_fps, abs_origin, duration
        )
    else:
        est_bpm, confidence = None, "none"
        onset_times = np.empty(0, dtype=np.float64)
        beat_times = np.empty(0, dtype=np.float64)

    # 3. Cut-to-beat alignment %
    # Snap beat grid points to nearby detected onsets (+/-50ms) so live tempo drift never causes false misses
    if confidence in ("high", "medium") and len(beat_times) > 0:
        if len(onset_times) > 0:
            snapped = []
            for bt in beat_times:
                diffs = np.abs(onset_times - bt)
                nearest_i = int(np.argmin(diffs))
                snapped.append(float(onset_times[nearest_i]) if diffs[nearest_i] <= 0.05 else float(bt))
            ref_events = np.array(snapped, dtype=np.float64)
        else:
            ref_events = beat_times
    else:
        ref_events = onset_times
    cuts_in = [float(t) for t in (cut_timestamps or [])]
    # Exclude the initial frame at t == abs_origin (not a transition cut)
    transition_cuts = [t for t in cuts_in if t > abs_origin + 0.05]

    cut_matches: dict[float, dict] = {}
    aligned_count = 0
    for cut_t in transition_cuts:
        if len(ref_events) == 0:
            cut_matches[cut_t] = {"on_beat": False, "nearest_beat_delta_ms": None}
            continue
        delta_ms = round(float(np.min(np.abs(ref_events - cut_t)) * 1000.0), 1)
        on_beat = delta_ms <= beat_tolerance_ms
        if on_beat:
            aligned_count += 1
        cut_matches[cut_t] = {"on_beat": on_beat, "nearest_beat_delta_ms": delta_ms}

    alignment_pct = (
        round((aligned_count / len(transition_cuts)) * 100.0, 1) if transition_cuts else None
    )

    return {
        "duration_seconds": round(duration, 2),
        "avg_loudness_dbfs": avg_dbfs,
        "peak_dbfs": peak_dbfs,
        "silence_ratio": silence_ratio,
        "estimated_bpm": est_bpm,
        "bpm_confidence": confidence,
        "onset_count": int(len(onset_times)),
        "beat_tolerance_ms": beat_tolerance_ms,
        "transition_cuts": len(transition_cuts),
        "beat_aligned_cuts": aligned_count,
        "beat_alignment_pct": alignment_pct,
        "energy_curve_origin": round(abs_origin, 3),
        "energy_curve_duration": round(duration, 3),
        "energy_curve": curve,
        "cut_matches": cut_matches,
    }


def compute_pacing_stats(
    frames: list[dict],
    total_duration: float,
    start: float | None = None,
    end: float | None = None,
    audio_analysis: dict | None = None,
) -> dict | None:
    """Compute shot durations, median/avg shot length, cuts/min, motion & beat-sync per shot."""
    if not frames:
        return None
    clip_start = start or 0.0
    clip_end = end if end is not None else total_duration
    span = max(0.0, clip_end - clip_start)
    if span <= 0:
        span = max(0.0, frames[-1].get("shot_end_seconds", frames[-1]["seconds"]) - clip_start)

    cut_matches = (audio_analysis or {}).get("cut_matches") or {}

    shots: list[dict] = []
    for idx, frame in enumerate(frames):
        s_start = frame.get("shot_start_seconds", frame["seconds"])
        if "shot_end_seconds" in frame:
            s_end = frame["shot_end_seconds"]
        elif idx + 1 < len(frames):
            s_end = frames[idx + 1].get("shot_start_seconds", frames[idx + 1]["seconds"])
        else:
            s_end = max(clip_end, s_start)
        dur = round(max(0.0, s_end - s_start), 2)

        match = cut_matches.get(float(s_start)) if idx > 0 else None
        shot_entry = {
            "index": idx + 1,
            "frame_index": frame["index"],
            "rel_path": frame["rel_path"],
            "start_seconds": round(s_start, 2),
            "end_seconds": round(s_end, 2),
            "selected_seconds": round(frame["seconds"], 2),
            "start_timestamp": format_time(s_start, include_ms=True),
            "end_timestamp": format_time(s_end, include_ms=True),
            "duration_seconds": dur,
            "motion_score": frame.get("motion_score"),
            "motion_label": frame.get("motion_label"),
            "palette": frame.get("palette") or [],
            "on_beat": match["on_beat"] if match else None,
            "nearest_beat_delta_ms": match["nearest_beat_delta_ms"] if match else None,
        }
        shots.append(shot_entry)
        # Propagate shot-level fields back onto frame dict for contact sheets & markdown
        frame["shot_index"] = idx + 1
        frame["shot_duration_seconds"] = dur
        frame["on_beat"] = shot_entry["on_beat"]

    durations = [s["duration_seconds"] for s in shots if s["duration_seconds"] > 0]
    avg_dur = round(sum(durations) / len(durations), 2) if durations else 0.0
    med_dur = round(statistics.median(durations), 2) if durations else 0.0
    min_dur = round(min(durations), 2) if durations else 0.0
    max_dur = round(max(durations), 2) if durations else 0.0
    cuts = max(0, len(shots) - 1)
    cpm = round((cuts / span) * 60.0, 1) if span > 0 else 0.0

    motion_counts: dict[str, int] = {}
    for s in shots:
        lbl = s.get("motion_label")
        if lbl:
            motion_counts[lbl] = motion_counts.get(lbl, 0) + 1

    return {
        "shot_count": len(shots),
        "cut_count": cuts,
        "span_seconds": round(span, 2),
        "avg_shot_seconds": avg_dur,
        "median_shot_seconds": med_dur,
        "min_shot_seconds": min_dur,
        "max_shot_seconds": max_dur,
        "cuts_per_minute": cpm,
        "motion_breakdown": motion_counts,
        "shots": shots,
    }
