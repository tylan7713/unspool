"""Core yt-dlp + ffmpeg extraction and Markdown generation."""

from __future__ import annotations

import html
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse


def ensure_path() -> None:
    if os.name == "posix":
        extra = ["/opt/homebrew/bin", "/usr/local/bin"]
        current = os.environ.get("PATH", "").split(os.pathsep)
        merged = [p for p in extra if os.path.isdir(p) and p not in current] + current
        os.environ["PATH"] = os.pathsep.join(merged)


def get_version(binary: str, flag: str) -> str | None:
    try:
        proc = subprocess.run([binary, flag], capture_output=True, text=True, timeout=5)
        output = (proc.stdout or proc.stderr or "").strip().splitlines()
        return output[0].strip() if output else None
    except (OSError, subprocess.SubprocessError):
        return None


def install_hints(missing: list[str]) -> dict[str, str]:
    if not missing:
        return {}
    pkgs = sorted({"ffmpeg" if m in ("ffmpeg", "ffprobe") else m for m in missing})
    joined = " ".join(pkgs)
    system = platform.system()
    hints = {
        "macos": f"brew install {joined}",
        "linux_apt": f"sudo apt-get update && sudo apt-get install -y {joined}",
        "linux_dnf": f"sudo dnf install -y {joined}",
        "windows": " && ".join(
            "winget install yt-dlp.yt-dlp" if p == "yt-dlp" else "winget install Gyan.FFmpeg"
            for p in pkgs
        ),
    }
    if system == "Darwin":
        return {"recommended": hints["macos"], **hints}
    if system == "Windows":
        return {"recommended": hints["windows"], **hints}
    return {"recommended": hints["linux_apt"], **hints}


def check_dependencies() -> dict:
    ensure_path()
    bins = {
        "yt-dlp": ("--version", shutil.which("yt-dlp")),
        "ffmpeg": ("-version", shutil.which("ffmpeg")),
        "ffprobe": ("-version", shutil.which("ffprobe")),
    }
    found = {}
    missing = []
    for name, (flag, path) in bins.items():
        if path:
            found[name] = {"path": path, "version": get_version(path, flag)}
        else:
            missing.append(name)
    return {
        "ok": len(missing) == 0,
        "python": sys.version.split()[0],
        "os": platform.system(),
        "found": found,
        "missing": missing,
        "install_hints": install_hints(missing),
    }


def require_binary(name: str) -> str:
    ensure_path()
    path = shutil.which(name)
    if not path:
        hints = install_hints([name])
        sys.exit(f"Error: '{name}' not found on PATH. Install it with: {hints.get('recommended')}")
    return path


def is_url(value: str) -> bool:
    parsed = urlparse(value)
    return not value.startswith("-") and parsed.scheme in ("http", "https") and bool(parsed.netloc)


def parse_time(value: str) -> float:
    parts = value.strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"Invalid timestamp: {value!r} (use SS, MM:SS, or HH:MM:SS)")
    nums = [float(p) for p in parts]
    if any(n < 0 for n in nums):
        raise ValueError(f"Timestamp must be non-negative: {value!r}")
    total = 0.0
    for n in nums:
        total = total * 60.0 + n
    return total


def format_time(seconds: float, include_ms: bool = True) -> str:
    secs = max(0.0, seconds)
    whole = int(secs)
    frac = int(round((secs - whole) * 100))
    if frac == 100:
        whole += 1
        frac = 0
    h, rem = divmod(whole, 3600)
    m, s = divmod(rem, 60)
    base = f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
    return f"{base}.{frac:02d}" if include_ms else base


def yaml_escape(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").strip()
    return f'"{text}"'


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        err = (result.stderr or result.stdout or "").strip()
        sys.exit(f"Command failed ({result.returncode}): {' '.join(cmd[:4])}\n{err}")
    return result


def download_video(
    yt_dlp: str,
    url: str,
    run_dir: Path,
    sub_langs: str,
    cookies: str | None,
    cookies_from_browser: str | None,
) -> tuple[Path, dict, Path | None]:
    prefix = str(run_dir).replace("%", "%%")
    cmd = [
        yt_dlp,
        "--no-playlist",
        "--write-info-json",
        "--write-subs",
        "--write-auto-subs",
        "--sub-langs",
        sub_langs,
        "--convert-subs",
        "vtt",
        "-f",
        "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
        "--merge-output-format",
        "mp4",
        "-o",
        f"{prefix}/video.%(ext)s",
    ]
    if cookies and cookies_from_browser:
        sys.exit("Error: Use either --cookies or --cookies-from-browser, not both.")
    if cookies:
        cmd.extend(["--cookies", str(Path(cookies).expanduser().resolve())])
    elif cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])

    cmd.extend(["--", url])
    run_cmd(cmd)

    mp4_candidates = sorted(run_dir.glob("video*.mp4"))
    if not mp4_candidates:
        media_exts = {".mp4", ".mkv", ".webm", ".mov", ".m4v"}
        mp4_candidates = sorted(p for p in run_dir.iterdir() if p.suffix.lower() in media_exts)
    if not mp4_candidates:
        sys.exit(f"Error: yt-dlp finished but no video file was found in {run_dir}")
    video_path = mp4_candidates[0]

    info = {}
    info_files = sorted(run_dir.glob("video*.info.json"))
    if info_files:
        try:
            info = json.loads(info_files[0].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            info = {}

    vtt_files = sorted(run_dir.glob("*.vtt"))
    vtt_path = vtt_files[0] if vtt_files else None
    return video_path, info, vtt_path


def parse_frame_rate(rate_str: str | None) -> float | None:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return None
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            den_f = float(den)
            return round(float(num) / den_f, 3) if den_f else None
        except ValueError:
            return None
    try:
        return round(float(rate_str), 3)
    except ValueError:
        return None


def probe_video(ffprobe: str, video_path: Path) -> dict:
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = run_cmd(cmd)
    data = json.loads(proc.stdout)
    fmt = data.get("format", {})
    vstream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    astream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})
    duration = float(fmt.get("duration") or vstream.get("duration") or 0.0)
    source_fps = parse_frame_rate(vstream.get("avg_frame_rate")) or parse_frame_rate(vstream.get("r_frame_rate"))
    return {
        "duration": round(duration, 2),
        "width": vstream.get("width"),
        "height": vstream.get("height"),
        "source_fps": source_fps,
        "video_codec": vstream.get("codec_name"),
        "audio_codec": astream.get("codec_name"),
        "size_bytes": int(fmt.get("size") or video_path.stat().st_size),
    }


def _strip_rolling_overlap(prev: str, curr: str) -> str:
    """Remove progressive rolling-caption prefix duplication from YouTube VTT cues."""
    if not prev or not curr:
        return curr
    if curr == prev or prev.endswith(curr):
        return ""
    if curr.startswith(prev):
        return curr[len(prev):].strip()
    prev_words = prev.split()
    curr_words = curr.split()
    max_k = min(len(prev_words), len(curr_words))
    for k in range(max_k, 1, -1):
        if prev_words[-k:] == curr_words[:k]:
            return " ".join(curr_words[k:]).strip()
    return curr


def parse_vtt_cues(vtt_path: Path) -> list[dict]:
    time_re = re.compile(r"^((?:\d{1,2}:)?\d{2}:\d{2}\.\d{3})\s+-->\s+((?:\d{1,2}:)?\d{2}:\d{2}\.\d{3})")
    tag_re = re.compile(r"<[^>]+>")
    cues: list[dict] = []
    cur_start: float | None = None
    cur_end: float | None = None
    cur_lines: list[str] = []
    prev_raw = ""

    def flush() -> None:
        nonlocal cur_lines, prev_raw
        if cur_start is None or not cur_lines:
            cur_lines = []
            return
        raw_text = re.sub(r"\s+", " ", " ".join(cur_lines)).strip()
        cur_lines = []
        if not raw_text:
            return
        delta = _strip_rolling_overlap(prev_raw, raw_text)
        prev_raw = raw_text
        if not delta:
            if cues:
                cues[-1]["end"] = max(cues[-1]["end"], cur_end or cur_start)
            return
        cues.append({"start": cur_start, "end": cur_end or cur_start, "text": delta})

    for raw in vtt_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            flush()
            continue
        if line.startswith(("WEBVTT", "Kind:", "Language:", "NOTE", "STYLE")):
            continue
        m = time_re.match(line)
        if m:
            flush()
            cur_start = parse_time(m.group(1))
            cur_end = parse_time(m.group(2))
            continue
        if line.isdigit() and cur_start is None:
            continue
        cleaned = html.unescape(tag_re.sub("", line)).strip()
        if cleaned:
            cur_lines.append(cleaned)
    flush()
    return cues


def write_transcript(cues: list[dict], out_path: Path, start: float | None, end: float | None) -> list[dict]:
    filtered = [
        c
        for c in cues
        if (start is None or c["end"] >= start) and (end is None or c["start"] <= end)
    ]
    lines = [f"[{format_time(c['start'], include_ms=False)}] {c['text']}" for c in filtered]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return filtered


def trim_clip(ffmpeg: str, video_path: Path, out_path: Path, start: float | None, end: float | None) -> Path:
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    if start is not None:
        cmd.extend(["-ss", f"{start:.3f}"])
    cmd.extend(["-i", str(video_path)])
    if end is not None:
        clip_dur = end - (start or 0.0)
        if clip_dur <= 0:
            sys.exit("Error: --end must be greater than --start.")
        cmd.extend(["-t", f"{clip_dur:.3f}"])
    cmd.extend([
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-c:a", "aac", "-movflags", "+faststart",
        str(out_path),
    ])
    run_cmd(cmd)
    return out_path


def extract_frames(
    ffmpeg: str,
    video_path: Path,
    frames_dir: Path,
    mode: str,
    start: float | None,
    end: float | None,
    fps: float,
    scene_threshold: float,
    max_frames: int,
    width: int,
) -> list[dict]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    clip_start = start or 0.0

    filters: list[str] = []
    fps_mode = "passthrough"
    if mode == "fps":
        filters.append(f"fps={fps:.6f}")
        fps_mode = "vfr"
    elif mode == "scene":
        filters.append(f"select='eq(n,0)+gt(scene,{scene_threshold:.4f})'")
        fps_mode = "vfr"
    elif mode == "all":
        fps_mode = "passthrough"
    else:
        sys.exit(f"Error: Unknown mode {mode!r}")

    if width > 0:
        filters.append(f"scale={width}:-2:flags=lanczos")
    filters.append("showinfo")

    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "info"]
    if start is not None:
        cmd.extend(["-ss", f"{start:.3f}"])
    cmd.extend(["-i", str(video_path)])
    if end is not None:
        cmd.extend(["-t", f"{end - clip_start:.3f}"])

    cmd.extend(["-vf", ",".join(filters), "-fps_mode", fps_mode, "-q:v", "2"])
    if max_frames > 0:
        cmd.extend(["-frames:v", str(max_frames)])
    cmd.append(str(frames_dir / "frame_%05d.jpg"))

    proc = run_cmd(cmd)
    pts_re = re.compile(r"pts_time:\s*([0-9]+(?:\.[0-9]+)?)")
    pts_times = [float(m.group(1)) for m in pts_re.finditer(proc.stderr)]

    frame_files = sorted(frames_dir.glob("frame_*.jpg"))
    frames: list[dict] = []
    for idx, frame_path in enumerate(frame_files):
        raw_pts = pts_times[idx] if idx < len(pts_times) else (idx / fps if mode == "fps" else 0.0)
        abs_time = round(clip_start + raw_pts, 3)
        frames.append({
            "index": idx + 1,
            "path": str(frame_path),
            "rel_path": f"frames/{frame_path.name}",
            "seconds": abs_time,
            "timestamp": format_time(abs_time, include_ms=True),
        })
    return frames


def extract_audio(
    ffmpeg: str,
    video_path: Path,
    out_path: Path,
    start: float | None,
    end: float | None,
) -> Path:
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    if start is not None:
        cmd.extend(["-ss", f"{start:.3f}"])
    cmd.extend(["-i", str(video_path)])
    if end is not None:
        cmd.extend(["-t", f"{end - (start or 0.0):.3f}"])
    cmd.extend(["-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", str(out_path)])
    run_cmd(cmd)
    return out_path


def align_spoken_text(frames: list[dict], cues: list[dict]) -> list[str]:
    if not cues or not frames:
        return ["" for _ in frames]
    aligned: list[str] = []
    for idx, frame in enumerate(frames):
        window_start = frame["seconds"]
        window_end = frames[idx + 1]["seconds"] if idx + 1 < len(frames) else window_start + 5.0
        parts = [
            c["text"]
            for c in cues
            if c["start"] < window_end and c["end"] >= window_start
        ]
        seen: set[str] = set()
        unique_parts: list[str] = []
        for p in parts:
            if p not in seen:
                seen.add(p)
                unique_parts.append(p)
        aligned.append(" ".join(unique_parts))
    return aligned


def write_training_markdown(
    out_path: Path,
    metadata: dict,
    cues: list[dict],
    frames: list[dict],
    audio_path: Path | None,
    mode: str,
) -> Path:
    title = metadata.get("title") or "Untitled Video"
    res = f"{metadata['width']}x{metadata['height']}" if metadata.get("width") and metadata.get("height") else "unknown"
    tags = metadata.get("tags") or []

    lines = [
        "---",
        f"title: {yaml_escape(title)}",
        f"source_url: {yaml_escape(metadata.get('url'))}",
        f"platform: {yaml_escape(metadata.get('platform'))}",
        f"creator: {yaml_escape(metadata.get('uploader'))}",
        f"upload_date: {yaml_escape(metadata.get('upload_date'))}",
        f"duration_seconds: {yaml_escape(metadata.get('duration'))}",
        f"resolution: {yaml_escape(res)}",
        f"source_fps: {yaml_escape(metadata.get('source_fps'))}",
        f"extraction_mode: {yaml_escape(mode)}",
        f"frame_count: {len(frames)}",
        f"has_captions: {yaml_escape(bool(cues))}",
        "---",
        "",
        f"# {title}",
        "",
        "## Source Metadata",
        "",
        f"- **Platform:** {metadata.get('platform') or 'local'}",
        f"- **Creator:** {metadata.get('uploader') or 'unknown'}",
        f"- **URL:** {metadata.get('url') or ''}",
        f"- **Duration:** {format_time(metadata.get('duration') or 0.0, include_ms=False)} ({metadata.get('duration')}s)",
        f"- **Resolution:** {res} @ {metadata.get('source_fps') or 'unknown'} fps",
    ]
    if tags:
        lines.append(f"- **Tags:** {', '.join(str(t) for t in tags[:20])}")

    description = (metadata.get("description") or "").strip()
    if description:
        lines.extend(["", "## Original Description", "", description])

    lines.extend(["", "## Transcript", ""])
    if cues:
        for c in cues:
            lines.append(f"- `[{format_time(c['start'], include_ms=False)}]` {c['text']}")
    elif audio_path is not None:
        lines.append(
            f"_No captions were provided by the platform. Extracted audio is available at `{audio_path.name}` for transcription._"
        )
    else:
        lines.append("_No captions or audio track found._")

    lines.extend(["", "## Frame-by-Frame Timeline", ""])
    if frames:
        spoken_per_frame = align_spoken_text(frames, cues)
        for frame, spoken in zip(frames, spoken_per_frame):
            lines.append(f"### Frame {frame['index']:05d} — `{frame['timestamp']}`")
            lines.append("")
            lines.append(f"![Frame {frame['index']:05d} at {frame['timestamp']}]({frame['rel_path']})")
            lines.append("")
            if spoken:
                lines.append(f"- **Spoken:** {spoken}")
            lines.append(f"- **Timestamp:** `{frame['timestamp']}` ({frame['seconds']}s)")
            lines.append(f"- **File:** `{frame['rel_path']}`")
            lines.append("")
    else:
        lines.append("_Frame extraction was skipped (`--no-frames`)._")

    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out_path


def make_run_dir(base_dir: Path, source: str) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug_src = urlparse(source).path if is_url(source) else Path(source).stem
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", slug_src).strip("_")[:32] or "video"
    candidate = (base_dir / f"{stamp}_{slug}").resolve()
    suffix = 1
    while candidate.exists():
        suffix += 1
        candidate = (base_dir / f"{stamp}_{slug}_{suffix}").resolve()
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def run_extract(
    source: str,
    out_dir: str = "./unspool-runs",
    mode: str = "fps",
    fps: float = 1.0,
    scene_threshold: float = 0.25,
    max_frames: int = 0,
    width: int = 1024,
    start: float | None = None,
    end: float | None = None,
    save_clip: bool = False,
    no_frames: bool = False,
    audio: bool = False,
    sub_langs: str = "en.*,en",
    cookies: str | None = None,
    cookies_from_browser: str | None = None,
) -> dict:
    if fps <= 0:
        sys.exit("Error: --fps must be > 0.")
    if width < 0:
        sys.exit("Error: --width must be >= 0.")
    if not 0.0 < scene_threshold < 1.0:
        sys.exit("Error: --scene-threshold must be between 0 and 1.")
    if start is not None and end is not None and end <= start:
        sys.exit("Error: --end must be greater than --start.")

    ffmpeg = require_binary("ffmpeg")
    ffprobe = require_binary("ffprobe")
    run_dir = make_run_dir(Path(out_dir).expanduser(), source)

    info: dict = {}
    vtt_path: Path | None = None
    if is_url(source):
        yt_dlp = require_binary("yt-dlp")
        video_path, info, vtt_path = download_video(
            yt_dlp, source, run_dir, sub_langs, cookies, cookies_from_browser
        )
    else:
        video_path = Path(source).expanduser().resolve()
        if not video_path.is_file():
            sys.exit(f"Error: Local file not found: {video_path}")

    probe = probe_video(ffprobe, video_path)

    clip_path: Path | None = None
    if save_clip and (start is not None or end is not None):
        clip_path = trim_clip(ffmpeg, video_path, run_dir / "clip.mp4", start, end)

    cues: list[dict] = []
    transcript_path: Path | None = None
    if vtt_path is not None:
        raw_cues = parse_vtt_cues(vtt_path)
        transcript_path = run_dir / "transcript.txt"
        cues = write_transcript(raw_cues, transcript_path, start, end)

    audio_path: Path | None = None
    if (audio or not cues) and probe.get("audio_codec"):
        audio_path = extract_audio(ffmpeg, video_path, run_dir / "audio.mp3", start, end)

    frames: list[dict] = []
    if not no_frames:
        frames = extract_frames(
            ffmpeg,
            video_path,
            run_dir / "frames",
            mode,
            start,
            end,
            fps,
            scene_threshold,
            max_frames,
            width,
        )

    metadata = {
        "title": info.get("title") or video_path.stem,
        "uploader": info.get("uploader") or info.get("channel"),
        "platform": info.get("extractor_key") or info.get("extractor") or "local",
        "upload_date": info.get("upload_date"),
        "url": info.get("webpage_url") or source,
        "tags": info.get("tags") or [],
        "description": (info.get("description") or "")[:3000],
        **probe,
    }

    markdown_path = write_training_markdown(
        run_dir / "video.md", metadata, cues, frames, audio_path, mode
    )

    summary = {
        "run_dir": str(run_dir),
        "markdown_path": str(markdown_path),
        "video_path": str(video_path),
        "clip_path": str(clip_path) if clip_path else None,
        "audio_path": str(audio_path) if audio_path else None,
        "transcript_path": str(transcript_path) if transcript_path else None,
        "frames_dir": str(run_dir / "frames") if frames else None,
        "extraction_mode": mode,
        "frame_count": len(frames),
        "metadata": metadata,
    }

    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps({**summary, "frames": frames}, indent=2) + "\n", encoding="utf-8")
    return {**summary, "summary_path": str(summary_path)}
