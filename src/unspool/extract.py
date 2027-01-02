"""Frame extraction (`all`, `fps`, `scene` with clean-shot selection, `keyframes`, `timestamps`)."""

from __future__ import annotations

import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .analysis import analyze_shots_visual, default_smart_budget, extract_palette_from_rgb, select_budgeted_shots
from .media import (
    IMAGE_EXTS,
    VIDEO_EXTS,
    UnspoolError,
    detect_hwaccel,
    format_time,
    local_ffmpeg_input,
    probe_video,
    run_cmd,
)

PTS_RE = re.compile(r"pts_time:\s*([0-9]+(?:\.[0-9]+)?)")


def detect_scene_cuts(
    ffmpeg: str,
    video_path: Path,
    scene_threshold: float,
    *,
    local_start: float | None = None,
    local_end: float | None = None,
    abs_origin: float = 0.0,
    max_frames: int = 0,
    crop_filter: str | None = None,
    ffmpeg_threads: int = 0,
) -> list[float]:
    """Fast analysis-only pass to detect exact scene cut timestamps without writing blurry JPEGs."""
    clip_start = local_start or 0.0
    filters: list[str] = []
    if crop_filter:
        filters.append(crop_filter)
    filters.extend([
        "scale=320:-2:flags=fast_bilinear",
        f"select='eq(n,0)+gt(scene,{scene_threshold:.4f})'",
        "showinfo",
    ])
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "info", "-threads", str(ffmpeg_threads)]
    if local_start is not None:
        cmd.extend(["-ss", f"{local_start:.3f}"])
    cmd.extend(local_ffmpeg_input(video_path))
    if local_end is not None:
        cmd.extend(["-t", f"{local_end - clip_start:.3f}"])
    cmd.extend(["-vf", ",".join(filters), "-fps_mode", "vfr", "-f", "null", "-"])

    proc = run_cmd(cmd)
    pts_times = [round(abs_origin + float(m.group(1)), 3) for m in PTS_RE.finditer(proc.stderr)]
    if not pts_times:
        pts_times = [round(abs_origin, 3)]
    if max_frames > 0:
        pts_times = pts_times[:max_frames]
    return pts_times


def extract_timestamps(
    ffmpeg: str,
    video_path: Path,
    frames_dir: Path,
    timestamps: list[float],
    width: int,
    *,
    crop_filter: str | None = None,
    ffmpeg_threads: int = 0,
    local_offset: float = 0.0,
    start_index: int = 1,
    filename_prefix: str = "frame",
) -> list[dict]:
    """Fast-seek extraction of exact timestamps in parallel (<1s even on long videos).

    `timestamps` are absolute source timestamps; `local_offset` is subtracted when seeking
    inside a section-sliced `video_path` (0.0 for full files).
    """
    frames_dir.mkdir(parents=True, exist_ok=True)

    def fetch_one(item: tuple[int, float]) -> dict | None:
        seq_idx, abs_ts = item
        seek_ts = max(0.0, abs_ts - local_offset)
        out_path = frames_dir / f"{filename_prefix}_{seq_idx:05d}.jpg"
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            str(max(1, ffmpeg_threads) if ffmpeg_threads > 0 else 1),
            "-ss",
            f"{seek_ts:.3f}",
            *local_ffmpeg_input(video_path),
        ]
        vf_parts: list[str] = []
        if crop_filter:
            vf_parts.append(crop_filter)
        if width > 0:
            vf_parts.append(f"scale={width}:-2:flags=lanczos")
        if vf_parts:
            cmd.extend(["-vf", ",".join(vf_parts)])
        cmd.extend(["-frames:v", "1", "-q:v", "2", str(out_path)])
        run_cmd(cmd)
        if not out_path.is_file():
            return None
        rounded = round(abs_ts, 3)
        return {
            "index": seq_idx,
            "path": str(out_path),
            "rel_path": f"{frames_dir.name}/{out_path.name}",
            "seconds": rounded,
            "timestamp": format_time(rounded, include_ms=True),
        }

    indexed = [(start_index + i, ts) for i, ts in enumerate(timestamps)]
    workers = min(4, max(1, len(indexed)))
    if workers == 1:
        raw_results = [fetch_one(it) for it in indexed]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            raw_results = list(pool.map(fetch_one, indexed))

    frames = [r for r in raw_results if r is not None]
    for new_i, fr in enumerate(frames, start=start_index):
        fr["index"] = new_i
    return frames


def extract_clean_scene_frames(
    ffmpeg: str,
    video_path: Path,
    frames_dir: Path,
    *,
    duration: float,
    scene_threshold: float,
    max_frames: int,
    width: int,
    shot_frame: str = "sharpest",
    local_start: float | None = None,
    local_end: float | None = None,
    abs_origin: float = 0.0,
    local_offset: float = 0.0,
    sample_timestamps: np.ndarray | None = None,
    sample_frames: np.ndarray | None = None,
    crop_filter: str | None = None,
    ffmpeg_threads: int = 0,
) -> list[dict]:
    """Detect exact scene cuts, pick the sharpest/midpoint settled frame per shot,
    score per-shot motion & HEX palette, and extract crisp full-res JPEGs."""
    cut_times = detect_scene_cuts(
        ffmpeg,
        video_path,
        scene_threshold,
        local_start=local_start,
        local_end=local_end,
        abs_origin=abs_origin,
        max_frames=max_frames,
        crop_filter=crop_filter,
        ffmpeg_threads=ffmpeg_threads,
    )

    clip_end_abs = (
        abs_origin + (local_end - (local_start or 0.0))
        if local_end is not None
        else abs_origin + max(0.0, duration - (local_start or 0.0))
    )

    shot_bounds: list[tuple[float, float]] = []
    for idx, s_start in enumerate(cut_times):
        s_end = cut_times[idx + 1] if idx + 1 < len(cut_times) else max(clip_end_abs, s_start)
        shot_bounds.append((s_start, s_end))

    s_ts = sample_timestamps if sample_timestamps is not None else np.empty(0, dtype=np.float64)
    s_fr = sample_frames if sample_frames is not None else np.empty((0, 0, 0, 3), dtype=np.uint8)
    shot_metrics = analyze_shots_visual(shot_bounds, s_ts, s_fr, shot_frame_mode=shot_frame)

    chosen_timestamps = [m["selected_seconds"] for m in shot_metrics]
    frames = extract_timestamps(
        ffmpeg,
        video_path,
        frames_dir,
        chosen_timestamps,
        width=width,
        crop_filter=crop_filter,
        ffmpeg_threads=ffmpeg_threads,
        local_offset=local_offset,
    )

    for fr, (s_start, s_end), metrics in zip(frames, shot_bounds, shot_metrics, strict=False):
        fr["shot_start_seconds"] = round(s_start, 3)
        fr["shot_end_seconds"] = round(s_end, 3)
        fr["shot_duration_seconds"] = round(max(0.0, s_end - s_start), 2)
        fr["sharpness"] = metrics["sharpness"]
        fr["motion_score"] = metrics["motion_score"]
        fr["motion_label"] = metrics["motion_label"]
        fr["palette"] = metrics["palette"]
    return frames


def extract_smart_budget_frames(
    ffmpeg: str,
    video_path: Path,
    frames_dir: Path,
    *,
    duration: float,
    budget: int,
    width: int,
    local_start: float | None = None,
    local_end: float | None = None,
    abs_origin: float = 0.0,
    local_offset: float = 0.0,
    sample_timestamps: np.ndarray | None = None,
    sample_frames: np.ndarray | None = None,
    chapters: list[dict] | None = None,
    heatmap_peaks: list[dict] | None = None,
    sponsor_segments: list[dict] | None = None,
    crop_filter: str | None = None,
    ffmpeg_threads: int = 0,
) -> list[dict]:
    """Adaptive token-budget sampling: pick up to `budget` high-information frames balancing
    visual transitions, chapter starts, YouTube heatmap peaks, gap fills, and shot sharpness."""
    span_end = (
        abs_origin + (local_end - (local_start or 0.0))
        if local_end is not None
        else abs_origin + max(0.0, duration - (local_start or 0.0))
    )
    eff_budget = budget if budget > 0 else default_smart_budget(max(0.1, span_end - abs_origin))
    s_ts = sample_timestamps if sample_timestamps is not None else np.empty(0, dtype=np.float64)
    s_fr = sample_frames if sample_frames is not None else np.empty((0, 0, 0, 3), dtype=np.uint8)

    plan = select_budgeted_shots(
        s_ts,
        s_fr,
        budget=eff_budget,
        span_start=abs_origin,
        span_end=span_end,
        chapters=chapters,
        heatmap_peaks=heatmap_peaks,
        sponsor_segments=sponsor_segments,
    )

    chosen_timestamps = [item["selected_seconds"] for item in plan]
    frames = extract_timestamps(
        ffmpeg,
        video_path,
        frames_dir,
        chosen_timestamps,
        width=width,
        crop_filter=crop_filter,
        ffmpeg_threads=ffmpeg_threads,
        local_offset=local_offset,
    )

    for fr, item in zip(frames, plan, strict=False):
        s_start = item["shot_start_seconds"]
        s_end = item["shot_end_seconds"]
        fr["shot_start_seconds"] = s_start
        fr["shot_end_seconds"] = s_end
        fr["shot_duration_seconds"] = round(max(0.0, s_end - s_start), 2)
        fr["selection_reason"] = item["selection_reason"]
        fr["sharpness"] = item["sharpness"]
        fr["motion_score"] = item["motion_score"]
        fr["motion_label"] = item["motion_label"]
        fr["palette"] = item["palette"]
    return frames


def extract_frames(
    ffmpeg: str,
    video_path: Path,
    frames_dir: Path,
    mode: str,
    video_codec: str | None,
    start: float | None,
    end: float | None,
    fps: float,
    scene_threshold: float,
    max_frames: int,
    width: int,
    dedup: bool = False,
    crop_filter: str | None = None,
    ffmpeg_threads: int = 0,
    abs_origin: float | None = None,
) -> list[dict]:
    """Direct ffmpeg streaming frame extraction for `all`, `fps`, `keyframes`, and raw `scene` (cut) modes."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    clip_start = start or 0.0
    origin = abs_origin if abs_origin is not None else clip_start

    filters: list[str] = []
    fps_mode = "passthrough"
    skip_nokey = False

    if mode == "fps":
        filters.append(f"fps={fps:.6f}")
        if crop_filter:
            filters.append(crop_filter)
        if width > 0:
            filters.append(f"scale={width}:-2:flags=fast_bilinear")
        fps_mode = "vfr"
    elif mode == "scene":
        if crop_filter:
            filters.append(crop_filter)
        if width > 0:
            filters.append(f"scale={width}:-2:flags=fast_bilinear")
        filters.append(f"select='eq(n,0)+gt(scene,{scene_threshold:.4f})'")
        fps_mode = "vfr"
    elif mode == "keyframes":
        skip_nokey = True
        if crop_filter:
            filters.append(crop_filter)
        if width > 0:
            filters.append(f"scale={width}:-2:flags=fast_bilinear")
        fps_mode = "passthrough"
    elif mode == "all":
        if crop_filter:
            filters.append(crop_filter)
        if width > 0:
            filters.append(f"scale={width}:-2:flags=fast_bilinear")
        fps_mode = "passthrough"
    else:
        raise UnspoolError(f"Unknown mode {mode!r}")

    if dedup:
        filters.append("mpdecimate=hi=768:lo=320:frac=0.33")
        fps_mode = "vfr"

    filters.append("showinfo")

    def build_cmd(hwaccel: str | None) -> list[str]:
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "info", "-threads", str(ffmpeg_threads)]
        if hwaccel:
            cmd.extend(["-hwaccel", hwaccel])
        if skip_nokey:
            cmd.extend(["-skip_frame", "nokey"])
        if start is not None:
            cmd.extend(["-ss", f"{start:.3f}"])
        cmd.extend(local_ffmpeg_input(video_path))
        if end is not None:
            cmd.extend(["-t", f"{end - clip_start:.3f}"])
        cmd.extend(["-vf", ",".join(filters), "-fps_mode", fps_mode, "-q:v", "2"])
        if max_frames > 0:
            cmd.extend(["-frames:v", str(max_frames)])
        cmd.append(str(frames_dir / "frame_%05d.jpg"))
        return cmd

    hwaccel = (
        detect_hwaccel(ffmpeg, video_codec)
        if (not skip_nokey and mode in ("all", "fps"))
        else None
    )

    if hwaccel:
        proc = subprocess.run(build_cmd(hwaccel), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            for stale in frames_dir.glob("frame_*.jpg"):
                stale.unlink(missing_ok=True)
            proc = run_cmd(build_cmd(None))
    else:
        proc = run_cmd(build_cmd(None))

    pts_times = [float(m.group(1)) for m in PTS_RE.finditer(proc.stderr)]

    frame_files = sorted(frames_dir.glob("frame_*.jpg"))
    frames: list[dict] = []
    for idx, frame_path in enumerate(frame_files):
        raw_pts = pts_times[idx] if idx < len(pts_times) else (idx / fps if mode == "fps" else 0.0)
        abs_time = round(origin + raw_pts, 3)
        frames.append({
            "index": idx + 1,
            "path": str(frame_path),
            "rel_path": f"frames/{frame_path.name}",
            "seconds": abs_time,
            "timestamp": format_time(abs_time, include_ms=True),
        })
    return frames


def extract_carousel_items(
    ffmpeg: str,
    ffprobe: str,
    items: list[Path],
    frames_dir: Path,
    *,
    width: int = 1024,
    mode: str = "scene",
    fps: float = 1.0,
    scene_threshold: float = 0.25,
    ffmpeg_threads: int = 0,
) -> tuple[list[dict], list[dict]]:
    """Extract frames uniformly across mixed photo + video carousel slides (Instagram posts or local folders)."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    combined_frames: list[dict] = []
    manifest: list[dict] = []
    cursor_time = 0.0
    seq = 0

    for slide_idx, item in enumerate(items, start=1):
        ext = item.suffix.lower()
        if ext in IMAGE_EXTS:
            seq += 1
            dest = frames_dir / f"frame_{seq:05d}.jpg"
            with Image.open(item) as im:
                rgb = im.convert("RGB")
                if width > 0 and rgb.width > width:
                    new_h = max(16, int(round(rgb.height * (width / rgb.width))))
                    rgb = rgb.resize((width, new_h), Image.Resampling.LANCZOS)
                rgb.save(dest, format="JPEG", quality=92)
                palette = extract_palette_from_rgb(np.asarray(rgb, dtype=np.uint8), n_colors=3)
                im_w, im_h = rgb.size
            combined_frames.append({
                "index": seq,
                "path": str(dest),
                "rel_path": f"frames/{dest.name}",
                "seconds": round(cursor_time, 3),
                "timestamp": format_time(cursor_time, include_ms=True),
                "slide_index": slide_idx,
                "media_type": "image",
                "source_file": item.name,
                "palette": palette,
            })
            manifest.append({
                "slide_index": slide_idx,
                "media_type": "image",
                "file": item.name,
                "width": im_w,
                "height": im_h,
                "frame_count": 1,
            })
            cursor_time += 1.0
        elif ext in VIDEO_EXTS:
            probe = probe_video(ffprobe, item)
            sub_dir = frames_dir / f"_slide_{slide_idx:03d}"
            eff_mode = "scene" if mode in ("scene", "smart") else mode
            slide_frames = extract_frames(
                ffmpeg,
                item,
                sub_dir,
                mode=eff_mode,
                video_codec=probe.get("video_codec"),
                start=None,
                end=None,
                fps=fps,
                scene_threshold=scene_threshold,
                max_frames=12,
                width=width,
                dedup=False,
                ffmpeg_threads=ffmpeg_threads,
                abs_origin=0.0,
            )
            moved = 0
            for sf in slide_frames:
                src_f = Path(sf["path"])
                if not src_f.is_file():
                    continue
                seq += 1
                dest = frames_dir / f"frame_{seq:05d}.jpg"
                src_f.replace(dest)
                with Image.open(dest) as im:
                    palette = extract_palette_from_rgb(np.asarray(im.convert("RGB"), dtype=np.uint8), n_colors=3)
                abs_t = round(cursor_time + float(sf["seconds"]), 3)
                combined_frames.append({
                    "index": seq,
                    "path": str(dest),
                    "rel_path": f"frames/{dest.name}",
                    "seconds": abs_t,
                    "timestamp": format_time(abs_t, include_ms=True),
                    "slide_index": slide_idx,
                    "media_type": "video",
                    "source_file": item.name,
                    "palette": palette,
                })
                moved += 1
            for leftover in sub_dir.glob("*"):
                leftover.unlink(missing_ok=True)
            if sub_dir.is_dir():
                sub_dir.rmdir()
            dur = float(probe.get("duration") or 1.0)
            manifest.append({
                "slide_index": slide_idx,
                "media_type": "video",
                "file": item.name,
                "duration_seconds": round(dur, 2),
                "width": probe.get("width"),
                "height": probe.get("height"),
                "frame_count": moved,
            })
            cursor_time += max(1.0, dur)

    return combined_frames, manifest
