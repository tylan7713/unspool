"""First-class `unspool zoom <run_dir>` workflow for on-demand frames & motion micro-clips."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from PIL import Image

from .extract import extract_frames, extract_timestamps
from .media import UnspoolError, format_time, local_ffmpeg_input, parse_time, probe_video, require_binary, run_cmd

MEDIA_EXTS = frozenset({".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi", ".ts"})


def parse_time_range(value: str) -> tuple[float, float]:
    """Parse a time range like '0:04-0:07' or '12.5-18' into (start_s, end_s)."""
    parts = [p.strip() for p in value.split("-", 1)]
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Invalid time range {value!r} (expected START-END, e.g. 0:04-0:07)")
    start_s = parse_time(parts[0])
    end_s = parse_time(parts[1])
    if end_s <= start_s:
        raise ValueError(f"Range end must be greater than start: {value!r}")
    return start_s, end_s


def parse_shot_list(value: str) -> list[int]:
    """Parse comma-separated 1-based shot numbers like '2,5,8'."""
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts:
        raise ValueError("--shots requires at least one 1-based shot number (e.g. 2,5,8)")
    nums: list[int] = []
    for p in parts:
        n = int(p)
        if n <= 0:
            raise ValueError(f"Shot numbers must be >= 1, got {n}")
        if n not in nums:
            nums.append(n)
    return nums


def _next_sequence_index(directory: Path, prefix: str) -> int:
    if not directory.is_dir():
        return 1
    pat = re.compile(rf"^{re.escape(prefix)}_(\d+)")
    highest = 0
    for entry in directory.iterdir():
        m = pat.match(entry.stem)
        if m:
            highest = max(highest, int(m.group(1)))
    return highest + 1


def _resolve_run_context(run_dir: Path) -> tuple[Path, Path, dict, float]:
    resolved = run_dir.expanduser().resolve()
    if not resolved.is_dir():
        raise UnspoolError(f"Run directory not found: {resolved}")

    summary: dict = {}
    summary_path = resolved / "summary.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            summary = {}

    video_path: Path | None = None
    candidates: list[Path] = []
    if summary.get("video_path"):
        candidates.append(Path(summary["video_path"]))
    candidates.extend(sorted(resolved.glob("video*.mp4")))
    candidates.extend(sorted(p for p in resolved.iterdir() if p.is_file() and p.suffix.lower() in MEDIA_EXTS))

    for cand in candidates:
        try:
            real_cand = cand.expanduser().resolve(strict=True)
        except OSError:  # noqa: S112
            continue
        if real_cand.is_file() and real_cand.suffix.lower() in MEDIA_EXTS:
            video_path = real_cand
            break

    if video_path is None:
        raise UnspoolError(
            f"No video file found in {resolved} (or referenced by summary.json). "
            "Cannot zoom after raw video has been cleaned."
        )

    local_offset = float(summary.get("video_time_origin") or 0.0)
    return resolved, video_path, summary, local_offset


def export_motion_clip(
    ffmpeg: str,
    video_path: Path,
    out_path: Path,
    *,
    start: float,
    end: float,
    fmt: str = "webp",
    fps: float = 15.0,
    width: int = 480,
    local_offset: float = 0.0,
    ffmpeg_threads: int = 0,
) -> Path:
    """Export a smooth looping motion micro-clip (WebP, GIF, or MP4) for a key transition or shot."""
    dur = end - start
    if dur <= 0:
        raise UnspoolError("Clip end time must be greater than start time.")

    seek_start = max(0.0, start - local_offset)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scale_expr = f"scale={width}:-2:flags=lanczos" if width > 0 else "null"
    fmt_low = fmt.lower()

    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        str(ffmpeg_threads),
        "-ss",
        f"{seek_start:.3f}",
        *local_ffmpeg_input(video_path),
        "-t",
        f"{dur:.3f}",
    ]

    if fmt_low == "webp":
        # Pipe raw RGB24 from ffmpeg into Pillow animated WebP so it works on EVERY ffmpeg build
        # (including Homebrew ffmpeg builds compiled without libwebp / libwebp_anim).
        ffprobe = require_binary("ffprobe")
        meta = probe_video(ffprobe, video_path)
        src_w = int(meta.get("width") or 640)
        src_h = int(meta.get("height") or 360)
        out_w = (min(width, src_w) // 2) * 2 if width > 0 else (src_w // 2) * 2
        out_w = max(16, out_w)
        out_h = max(16, (int(round(src_h * (out_w / max(1, src_w)))) // 2) * 2)
        cmd.extend([
            "-vf",
            f"fps={fps:.3f},scale={out_w}:{out_h}:flags=lanczos",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0 or not proc.stdout:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise UnspoolError(f"Failed decoding clip frames for WebP export:\n{err}")
        frame_bytes = out_w * out_h * 3
        n_frames = len(proc.stdout) // frame_bytes
        if n_frames == 0:
            raise UnspoolError("No frames decoded in requested clip range for WebP export.")
        pil_frames = [
            Image.frombytes("RGB", (out_w, out_h), proc.stdout[i * frame_bytes : (i + 1) * frame_bytes])
            for i in range(n_frames)
        ]
        frame_ms = max(16, int(round(1000.0 / max(1.0, fps))))
        pil_frames[0].save(
            out_path,
            format="WEBP",
            save_all=True,
            append_images=pil_frames[1:],
            duration=frame_ms,
            loop=0,
            quality=75,
            method=4,
        )
        return out_path
    elif fmt_low == "gif":
        base = f"fps={fps:.3f},{scale_expr}" if width > 0 else f"fps={fps:.3f}"
        fc = f"[0:v]{base},split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer"
        cmd.extend(["-filter_complex", fc, "-loop", "0", "-an", str(out_path)])
    elif fmt_low == "mp4":
        if width > 0:
            cmd.extend(["-vf", scale_expr])
        cmd.extend([
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(out_path),
        ])
    else:
        raise UnspoolError(f"Unsupported clip format {fmt!r} (choose webp, gif, or mp4).")

    run_cmd(cmd)
    if not out_path.is_file():
        raise UnspoolError(f"ffmpeg did not write expected clip: {out_path}")
    return out_path


def _tag_time(sec: float) -> str:
    return format_time(sec, include_ms=False).replace(":", "m") + "s"


def run_zoom(
    run_dir: str | Path,
    *,
    timestamps: list[float] | None = None,
    shots: list[int] | None = None,
    start: float | None = None,
    end: float | None = None,
    fps: float | None = None,
    all_frames: bool = False,
    width: int = 0,
    clip_format: str | None = None,
    clip_fps: float = 15.0,
    clip_width: int = 480,
    hero: bool = False,
) -> dict:
    """Zoom into exact timestamps, shots, or dense time ranges inside an existing run directory."""
    if not timestamps and not shots and start is None and end is None:
        raise UnspoolError("Provide --timestamps, --shots/--shot, or --range/--start+--end to zoom.")

    ffmpeg = require_binary("ffmpeg")
    ffprobe = require_binary("ffprobe")
    resolved_dir, video_path, summary, local_offset = _resolve_run_context(Path(run_dir))
    probe = probe_video(ffprobe, video_path)
    duration_abs = local_offset + float(probe.get("duration") or 0.0)

    frames_out_dir = resolved_dir / ("hero_frames" if hero else "zoom")
    clips_out_dir = resolved_dir / ("hero_clips" if hero else "zoom")

    # Resolve requested shot entries from summary.json
    shot_map: dict[int, dict] = {}
    pacing_shots = ((summary.get("pacing") or {}).get("shots")) or []
    for sh in pacing_shots:
        if isinstance(sh, dict) and "index" in sh:
            shot_map[int(sh["index"])] = sh

    resolved_shots: list[dict] = []
    if shots:
        if not shot_map:
            raise UnspoolError(
                f"No pacing shot table found in {resolved_dir / 'summary.json'}. "
                "Use --timestamps or --range instead (or run with --preset reference / --mode scene)."
            )
        for s_num in shots:
            if s_num not in shot_map:
                raise UnspoolError(f"Shot #{s_num} not found (available shots: 1..{max(shot_map)}).")
            resolved_shots.append(shot_map[s_num])

    extracted_frames: list[dict] = []
    exported_clips: list[dict] = []

    # 1. Point timestamps (explicit --timestamps and/or --shots without range/clip/fps)
    point_times: list[float] = list(timestamps or [])
    if resolved_shots and not clip_format and not all_frames and fps is None:
        for sh in resolved_shots:
            ts = sh.get("selected_seconds")
            if ts is None:
                ts = 0.5 * (float(sh["start_seconds"]) + float(sh["end_seconds"]))
            point_times.append(float(ts))

    if point_times:
        seq = _next_sequence_index(frames_out_dir, "hero" if hero else "zoom")
        prefix = "hero" if hero else "zoom"
        extracted_frames.extend(
            extract_timestamps(
                ffmpeg,
                video_path,
                frames_out_dir,
                point_times,
                width=width,
                local_offset=local_offset,
                start_index=seq,
                filename_prefix=prefix,
            )
        )

    # 2. Time intervals from --range/--start+--end and/or --shots when clip or dense frames requested
    intervals: list[tuple[float, float, int | None]] = []
    if start is not None or end is not None:
        s_abs = start if start is not None else local_offset
        e_abs = end if end is not None else duration_abs
        if e_abs <= s_abs:
            raise UnspoolError("--end must be greater than --start.")
        intervals.append((s_abs, e_abs, None))

    if resolved_shots and (clip_format or all_frames or fps is not None):
        for sh in resolved_shots:
            s_abs = float(sh["start_seconds"])
            e_abs = float(sh["end_seconds"])
            if e_abs > s_abs:
                intervals.append((s_abs, e_abs, int(sh["index"])))

    for s_abs, e_abs, shot_num in intervals:
        # Dense frame extraction when requested (or when interval was passed without --clip)
        want_dense = all_frames or (fps is not None) or (not clip_format)
        if want_dense:
            eff_mode = "all" if all_frames else "fps"
            eff_fps = fps if fps is not None else 5.0
            sub_dir = frames_out_dir / f"seq_{_tag_time(s_abs)}_{_tag_time(e_abs)}"
            sub_frames = extract_frames(
                ffmpeg,
                video_path,
                sub_dir,
                mode=eff_mode,
                video_codec=probe.get("video_codec"),
                start=max(0.0, s_abs - local_offset),
                end=max(0.0, e_abs - local_offset),
                fps=eff_fps,
                scene_threshold=0.25,
                max_frames=0,
                width=width,
                dedup=False,
                abs_origin=s_abs,
            )
            for fr in sub_frames:
                fr["rel_path"] = str(Path(fr["path"]).relative_to(resolved_dir))
                if shot_num is not None:
                    fr["shot_index"] = shot_num
            extracted_frames.extend(sub_frames)

        # Motion micro-clip export
        if clip_format:
            clip_seq = _next_sequence_index(clips_out_dir, "clip")
            shot_tag = f"_shot{shot_num:02d}" if shot_num is not None else ""
            clip_name = f"clip_{clip_seq:03d}{shot_tag}_{_tag_time(s_abs)}-{_tag_time(e_abs)}.{clip_format.lower()}"
            clip_path = export_motion_clip(
                ffmpeg,
                video_path,
                clips_out_dir / clip_name,
                start=s_abs,
                end=e_abs,
                fmt=clip_format,
                fps=clip_fps,
                width=clip_width,
                local_offset=local_offset,
            )
            exported_clips.append({
                "path": str(clip_path),
                "rel_path": str(clip_path.relative_to(resolved_dir)),
                "format": clip_format.lower(),
                "start_seconds": round(s_abs, 3),
                "end_seconds": round(e_abs, 3),
                "duration_seconds": round(e_abs - s_abs, 2),
                "shot_index": shot_num,
                "hero": hero,
            })

    zoom_result = {
        "ok": True,
        "run_dir": str(resolved_dir),
        "hero": hero,
        "frame_count": len(extracted_frames),
        "clip_count": len(exported_clips),
        "frames": extracted_frames,
        "clips": exported_clips,
    }

    # Append zoom history to summary.json if present
    summary_path = resolved_dir / "summary.json"
    if summary_path.is_file() and summary:
        zooms = summary.setdefault("zooms", [])
        if isinstance(zooms, list):
            zooms.append({
                "hero": hero,
                "frame_count": len(extracted_frames),
                "clip_count": len(exported_clips),
                "frames": [f["rel_path"] for f in extracted_frames],
                "clips": exported_clips,
            })
            summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return zoom_result
