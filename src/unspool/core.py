"""Core yt-dlp + ffmpeg extraction, parallel batching, contact sheets, and Markdown generation."""

from __future__ import annotations

import html
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from .badges import stamp_contact_sheet


class UnspoolError(RuntimeError):
    """Raised when a single video extraction fails."""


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


def detect_transcribers() -> dict[str, str]:
    """Return available local speech-to-text binaries without requiring any."""
    ensure_path()
    candidates = ("mlx_whisper", "whisper", "whisper-cli")
    return {name: path for name in candidates if (path := shutil.which(name))}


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
        "optional_transcribers": detect_transcribers(),
        "install_hints": install_hints(missing),
    }


def require_binary(name: str) -> str:
    ensure_path()
    path = shutil.which(name)
    if not path:
        hints = install_hints([name])
        raise UnspoolError(f"'{name}' not found on PATH. Install it with: {hints.get('recommended')}")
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
        raise UnspoolError(f"Command failed ({result.returncode}): {' '.join(cmd[:4])}\n{err}")
    return result


def expand_playlist(
    url: str,
    cookies: str | None = None,
    cookies_from_browser: str | None = None,
) -> list[str]:
    yt_dlp = require_binary("yt-dlp")
    cmd = [yt_dlp, "--flat-playlist", "--print", "webpage_url"]
    if cookies and cookies_from_browser:
        raise UnspoolError("Use either --cookies or --cookies-from-browser, not both.")
    if cookies:
        cmd.extend(["--cookies", str(Path(cookies).expanduser().resolve())])
    elif cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])
    cmd.extend(["--", url])
    proc = run_cmd(cmd)
    urls = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return urls or [url]


def download_video(
    yt_dlp: str,
    url: str,
    run_dir: Path,
    sub_langs: str,
    max_height: int,
    video_only: bool,
    concurrent_fragments: int,
    cookies: str | None,
    cookies_from_browser: str | None,
) -> tuple[Path, dict, Path | None]:
    prefix = str(run_dir).replace("%", "%%")
    fmt = "bv*/b" if video_only else "bv*+ba/b"
    # yt-dlp `res:` measures the shorter edge min(width, height), so res:720 picks
    # 1280x720 on landscape YouTube AND 720x1280 on vertical Instagram Reels/Shorts.
    sort_spec = f"res:{max_height},vcodec:h264,ext:mp4" if max_height > 0 else "vcodec:h264,ext:mp4"

    cmd = [
        yt_dlp,
        "--no-playlist",
        "--concurrent-fragments",
        str(max(1, concurrent_fragments)),
        "--write-info-json",
        "--write-subs",
        "--write-auto-subs",
        "--sub-langs",
        sub_langs,
        "--convert-subs",
        "vtt",
        "-S",
        sort_spec,
        "-f",
        fmt,
        "--merge-output-format",
        "mp4",
        "-o",
        f"{prefix}/video.%(ext)s",
    ]
    if cookies and cookies_from_browser:
        raise UnspoolError("Use either --cookies or --cookies-from-browser, not both.")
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
        raise UnspoolError(f"yt-dlp finished but no video file was found in {run_dir}")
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


def trim_clip(
    ffmpeg: str,
    video_path: Path,
    out_path: Path,
    start: float | None,
    end: float | None,
    ffmpeg_threads: int = 0,
) -> Path:
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-threads", str(ffmpeg_threads)]
    if start is not None:
        cmd.extend(["-ss", f"{start:.3f}"])
    cmd.extend(["-i", str(video_path)])
    if end is not None:
        clip_dur = end - (start or 0.0)
        if clip_dur <= 0:
            raise UnspoolError("--end must be greater than --start.")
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
    video_codec: str | None,
    start: float | None,
    end: float | None,
    fps: float,
    scene_threshold: float,
    max_frames: int,
    width: int,
    dedup: bool = False,
    ffmpeg_threads: int = 0,
) -> list[dict]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    clip_start = start or 0.0

    filters: list[str] = []
    fps_mode = "passthrough"
    skip_nokey = False

    if mode == "fps":
        filters.append(f"fps={fps:.6f}")
        if width > 0:
            filters.append(f"scale={width}:-2:flags=fast_bilinear")
        fps_mode = "vfr"
    elif mode == "scene":
        # Scale BEFORE scene detection so gt(scene) doesn't scan 4K pixels unnecessarily
        if width > 0:
            filters.append(f"scale={width}:-2:flags=fast_bilinear")
        filters.append(f"select='eq(n,0)+gt(scene,{scene_threshold:.4f})'")
        fps_mode = "vfr"
    elif mode == "keyframes":
        skip_nokey = True
        if width > 0:
            filters.append(f"scale={width}:-2:flags=fast_bilinear")
        fps_mode = "passthrough"
    elif mode == "all":
        if width > 0:
            filters.append(f"scale={width}:-2:flags=fast_bilinear")
        fps_mode = "passthrough"
    else:
        raise UnspoolError(f"Unknown mode {mode!r}")

    if dedup:
        filters.append("mpdecimate=hi=768:lo=320:frac=0.33")
        fps_mode = "vfr"

    filters.append("showinfo")

    def build_cmd(use_hwaccel: bool) -> list[str]:
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "info", "-threads", str(ffmpeg_threads)]
        if use_hwaccel:
            cmd.extend(["-hwaccel", "videotoolbox"])
        if skip_nokey:
            cmd.extend(["-skip_frame", "nokey"])
        if start is not None:
            cmd.extend(["-ss", f"{start:.3f}"])
        cmd.extend(["-i", str(video_path)])
        if end is not None:
            cmd.extend(["-t", f"{end - clip_start:.3f}"])
        cmd.extend(["-vf", ",".join(filters), "-fps_mode", fps_mode, "-q:v", "2"])
        if max_frames > 0:
            cmd.extend(["-frames:v", str(max_frames)])
        cmd.append(str(frames_dir / "frame_%05d.jpg"))
        return cmd

    # VideoToolbox accelerates full-stream H.264/HEVC decode on macOS;
    # for keyframes mode, pure CPU with -skip_frame nokey is faster and avoids GPU copy overhead.
    try_hw = (
        platform.system() == "Darwin"
        and not skip_nokey
        and mode in ("all", "fps")
        and (video_codec or "").lower() in ("h264", "hevc")
    )

    if try_hw:
        proc = subprocess.run(build_cmd(True), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            for stale in frames_dir.glob("frame_*.jpg"):
                stale.unlink(missing_ok=True)
            proc = run_cmd(build_cmd(False))
    else:
        proc = run_cmd(build_cmd(False))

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


def extract_timestamps(
    ffmpeg: str,
    video_path: Path,
    frames_dir: Path,
    timestamps: list[float],
    width: int,
    ffmpeg_threads: int = 0,
) -> list[dict]:
    """Fast-seek extraction of exact user-specified timestamps (<1s even on long videos)."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames: list[dict] = []
    for idx, ts in enumerate(timestamps, start=1):
        out_path = frames_dir / f"frame_{idx:05d}.jpg"
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            str(ffmpeg_threads),
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(video_path),
        ]
        if width > 0:
            cmd.extend(["-vf", f"scale={width}:-2:flags=lanczos"])
        cmd.extend(["-frames:v", "1", "-q:v", "2", str(out_path)])
        run_cmd(cmd)
        if out_path.is_file():
            abs_time = round(ts, 3)
            frames.append({
                "index": len(frames) + 1,
                "path": str(out_path),
                "rel_path": f"frames/{out_path.name}",
                "seconds": abs_time,
                "timestamp": format_time(abs_time, include_ms=True),
            })
    return frames


def build_contact_sheets(
    ffmpeg: str,
    ffprobe: str,
    frames_dir: Path,
    sheets_dir: Path,
    frames: list[dict],
    cols: int = 4,
    rows: int = 4,
    tile_width: int = 360,
    stamp_badges: bool = True,
    ffmpeg_threads: int = 0,
) -> list[dict]:
    if not frames:
        return []
    sheets_dir.mkdir(parents=True, exist_ok=True)
    per_sheet = cols * rows
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        str(ffmpeg_threads),
        "-i",
        str(frames_dir / "frame_%05d.jpg"),
        "-vf",
        f"scale={tile_width}:-2:flags=fast_bilinear,tile={cols}x{rows}:padding=4:margin=4:color=black",
        "-q:v",
        "3",
        str(sheets_dir / "sheet_%03d.jpg"),
    ]
    run_cmd(cmd)
    sheet_files = sorted(sheets_dir.glob("sheet_*.jpg"))
    sheets: list[dict] = []
    for idx, sheet_path in enumerate(sheet_files):
        start_idx = idx * per_sheet
        chunk = frames[start_idx : start_idx + per_sheet]
        if not chunk:
            continue
        stamped = False
        if stamp_badges:
            labels = [
                f"#{f['index']:04d} {format_time(f['seconds'], include_ms=False)}"
                for f in chunk
            ]
            stamped = stamp_contact_sheet(ffmpeg, ffprobe, sheet_path, labels, cols=cols, rows=rows)
        sheets.append({
            "index": idx + 1,
            "path": str(sheet_path),
            "rel_path": f"contact_sheets/{sheet_path.name}",
            "start_frame": chunk[0]["index"],
            "end_frame": chunk[-1]["index"],
            "start_timestamp": chunk[0]["timestamp"],
            "end_timestamp": chunk[-1]["timestamp"],
            "layout": f"{cols}x{rows}",
            "stamped": stamped,
        })
    return sheets


def _find_whisper_cpp_model() -> Path | None:
    env_model = os.environ.get("UNSPOOL_WHISPER_MODEL")
    if env_model:
        p = Path(env_model).expanduser().resolve()
        if p.is_file():
            return p
    search_dirs = [
        Path.home() / ".cache" / "whisper-cpp",
        Path.home() / ".cache" / "whisper",
        Path.home() / ".local" / "share" / "whisper-cpp",
        Path("/opt/homebrew/share/whisper-cpp"),
        Path("/usr/local/share/whisper-cpp"),
    ]
    for directory in search_dirs:
        if directory.is_dir():
            matches = sorted(directory.glob("ggml-*.bin"))
            if matches:
                return matches[0]
    return None


def transcribe_audio_local(
    audio_path: Path,
    run_dir: Path,
    backend: str = "auto",
) -> tuple[Path | None, str | None, str | None]:
    """Run an installed local Whisper binary if available. Returns (vtt_path, used_backend, note)."""
    available = detect_transcribers()
    if backend == "off":
        return None, None, None
    if backend == "auto":
        if not available:
            return (
                None,
                None,
                "No local Whisper binary found (checked mlx_whisper, whisper, whisper-cli). "
                "Install one (e.g. `brew install whisper-cpp` or `uv tool install mlx-whisper`) or inspect audio.mp3 directly.",
            )
        chosen = next(iter(available))
    else:
        if backend not in available:
            return None, None, f"Requested local transcriber '{backend}' was not found on PATH."
        chosen = backend

    exe = available[chosen]
    out_dir = run_dir / "_asr"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        if chosen == "mlx_whisper":
            cmd = [exe, str(audio_path), "--output-dir", str(out_dir), "--output-format", "vtt"]
        elif chosen == "whisper":
            cmd = [exe, str(audio_path), "--output_dir", str(out_dir), "--output_format", "vtt", "--model", "base"]
        else:
            model_path = _find_whisper_cpp_model()
            if model_path is None:
                return (
                    None,
                    chosen,
                    "whisper-cli is installed, but no ggml-*.bin model was found. "
                    "Set UNSPOOL_WHISPER_MODEL=/path/to/ggml-base.en.bin (or place it in ~/.cache/whisper-cpp/).",
                )
            prefix = out_dir / "transcript"
            cmd = [exe, "-m", str(model_path), "-f", str(audio_path), "-ovtt", "-of", str(prefix)]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            tail = err[-1] if err else f"exit {proc.returncode}"
            return None, chosen, f"Local transcription with {chosen} failed: {tail}"
        vtts = sorted(out_dir.glob("*.vtt"))
        if not vtts:
            return None, chosen, f"{chosen} finished without producing a .vtt file."
        dest = run_dir / "whisper.vtt"
        shutil.move(str(vtts[0]), str(dest))
        return dest, chosen, None
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def extract_chapters(info: dict) -> list[dict]:
    """Normalize yt-dlp YouTube chapters into clean timestamped dicts."""
    raw = info.get("chapters") or []
    chapters: list[dict] = []
    for idx, ch in enumerate(raw, start=1):
        if not isinstance(ch, dict):
            continue
        title = str(ch.get("title") or "").strip()
        start_s = float(ch.get("start_time") or 0.0)
        end_s = float(ch.get("end_time") or start_s)
        if not title:
            continue
        chapters.append({
            "index": idx,
            "title": title,
            "start_seconds": round(start_s, 2),
            "end_seconds": round(end_s, 2),
            "start_timestamp": format_time(start_s, include_ms=False),
            "end_timestamp": format_time(end_s, include_ms=False),
        })
    return chapters


def _path_size(path: Path) -> int:
    if path.is_file() or path.is_symlink():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            try:
                total += (Path(root) / fname).stat().st_size
            except OSError:
                pass
    return total


def format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def clean_runs(targets: list[Path], dry_run: bool = False) -> dict:
    """Remove raw video, audio, frames, contact sheets, and scaffold files while protecting
    finished Markdown (`training.md`, `reference.md`, custom notes) and `hero_frames/`."""
    removable_dirs = {"frames", "contact_sheets", "_asr"}
    removable_exact = {"clip.mp4", "audio.mp3", "video.md", "summary.json", "transcript.txt", "whisper.vtt"}
    removable_prefixes = ("video.",)
    removable_exts = {".vtt", ".mp4", ".mkv", ".webm", ".mov", ".m4v", ".part"}

    removed: list[str] = []
    preserved: list[str] = []
    freed_bytes = 0

    for run_dir in targets:
        resolved = run_dir.expanduser().resolve()
        if not resolved.is_dir():
            raise UnspoolError(f"Run directory not found: {resolved}")
        for entry in sorted(resolved.iterdir()):
            name = entry.name
            if name in ("training.md", "reference.md", "hero_frames"):
                preserved.append(str(entry))
                continue
            should_remove = (
                (entry.is_dir() and name in removable_dirs)
                or (
                    entry.is_file()
                    and (
                        name in removable_exact
                        or name.startswith(removable_prefixes)
                        or entry.suffix.lower() in removable_exts
                    )
                )
            )
            if should_remove:
                freed_bytes += _path_size(entry)
                removed.append(str(entry))
                if not dry_run:
                    if entry.is_dir():
                        shutil.rmtree(entry)
                    else:
                        entry.unlink(missing_ok=True)
            else:
                preserved.append(str(entry))

    return {
        "ok": True,
        "dry_run": dry_run,
        "runs_cleaned": len(targets),
        "removed_count": len(removed),
        "freed_bytes": freed_bytes,
        "freed_human": format_bytes(freed_bytes),
        "removed": removed,
        "preserved": preserved,
    }


def extract_audio(
    ffmpeg: str,
    video_path: Path,
    out_path: Path,
    start: float | None,
    end: float | None,
    ffmpeg_threads: int = 0,
) -> Path:
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-threads", str(ffmpeg_threads)]
    if start is not None:
        cmd.extend(["-ss", f"{start:.3f}"])
    cmd.extend(["-i", str(video_path)])
    if end is not None:
        cmd.extend(["-t", f"{end - (start or 0.0):.3f}"])
    cmd.extend(["-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", str(out_path)])
    run_cmd(cmd)
    return out_path


def compute_pacing_stats(
    frames: list[dict],
    total_duration: float,
    start: float | None = None,
    end: float | None = None,
) -> dict | None:
    """Compute shot durations, median/avg shot length, and cuts-per-minute from scene cuts."""
    if not frames:
        return None
    clip_start = start or 0.0
    clip_end = end if end is not None else total_duration
    span = max(0.0, clip_end - clip_start)
    if span <= 0:
        span = max(0.0, frames[-1]["seconds"] - clip_start)

    shots: list[dict] = []
    for idx, frame in enumerate(frames):
        s_start = frame["seconds"]
        s_end = frames[idx + 1]["seconds"] if idx + 1 < len(frames) else max(clip_end, s_start)
        dur = round(max(0.0, s_end - s_start), 2)
        shots.append({
            "index": idx + 1,
            "frame_index": frame["index"],
            "rel_path": frame["rel_path"],
            "start_seconds": round(s_start, 2),
            "end_seconds": round(s_end, 2),
            "start_timestamp": frame["timestamp"],
            "end_timestamp": format_time(s_end, include_ms=True),
            "duration_seconds": dur,
        })

    durations = [s["duration_seconds"] for s in shots if s["duration_seconds"] > 0]
    avg_dur = round(sum(durations) / len(durations), 2) if durations else 0.0
    med_dur = round(statistics.median(durations), 2) if durations else 0.0
    min_dur = round(min(durations), 2) if durations else 0.0
    max_dur = round(max(durations), 2) if durations else 0.0
    cuts = max(0, len(shots) - 1)
    cpm = round((cuts / span) * 60.0, 1) if span > 0 else 0.0

    return {
        "shot_count": len(shots),
        "cut_count": cuts,
        "span_seconds": round(span, 2),
        "avg_shot_seconds": avg_dur,
        "median_shot_seconds": med_dur,
        "min_shot_seconds": min_dur,
        "max_shot_seconds": max_dur,
        "cuts_per_minute": cpm,
        "shots": shots,
    }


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
    contact_sheets: list[dict],
    audio_path: Path | None,
    mode: str,
    preset: str = "tutorial",
    pacing: dict | None = None,
) -> Path:
    title = metadata.get("title") or "Untitled Video"
    res = f"{metadata['width']}x{metadata['height']}" if metadata.get("width") and metadata.get("height") else "unknown"
    tags = metadata.get("tags") or []

    lines = [
        "---",
        f"title: {yaml_escape(title)}",
        f"preset: {yaml_escape(preset)}",
        f"source_url: {yaml_escape(metadata.get('url'))}",
        f"platform: {yaml_escape(metadata.get('platform'))}",
        f"creator: {yaml_escape(metadata.get('uploader'))}",
        f"upload_date: {yaml_escape(metadata.get('upload_date'))}",
        f"duration_seconds: {yaml_escape(metadata.get('duration'))}",
        f"resolution: {yaml_escape(res)}",
        f"source_fps: {yaml_escape(metadata.get('source_fps'))}",
        f"extraction_mode: {yaml_escape(mode)}",
        f"frame_count: {len(frames)}",
        f"contact_sheet_count: {len(contact_sheets)}",
        f"has_captions: {yaml_escape(bool(cues))}",
    ]
    if pacing:
        lines.extend([
            f"shot_count: {pacing['shot_count']}",
            f"avg_shot_seconds: {pacing['avg_shot_seconds']}",
            f"median_shot_seconds: {pacing['median_shot_seconds']}",
            f"cuts_per_minute: {pacing['cuts_per_minute']}",
        ])
    lines.extend([
        "---",
        "",
        f"# {title}",
        "",
        "## Source Metadata",
        "",
        f"- **Preset:** {preset}",
        f"- **Platform:** {metadata.get('platform') or 'local'}",
        f"- **Creator:** {metadata.get('uploader') or 'unknown'}",
        f"- **URL:** {metadata.get('url') or ''}",
        f"- **Duration:** {format_time(metadata.get('duration') or 0.0, include_ms=False)} ({metadata.get('duration')}s)",
        f"- **Resolution:** {res} @ {metadata.get('source_fps') or 'unknown'} fps",
    ])
    if tags:
        lines.append(f"- **Tags:** {', '.join(str(t) for t in tags[:20])}")

    chapters = metadata.get("chapters") or []
    if chapters:
        lines.extend([
            "",
            "## Chapters",
            "",
            "| # | Start | End | Title |",
            "|---:|---|---|---|",
        ])
        for ch in chapters:
            lines.append(
                f"| {ch['index']} | `{ch['start_timestamp']}` | `{ch['end_timestamp']}` | {ch['title']} |"
            )

    if pacing:
        lines.extend([
            "",
            "## Pacing & Cut Rhythm (Auto-Measured)",
            "",
            f"- **Detected shots:** {pacing['shot_count']} ({pacing['cut_count']} cuts)",
            f"- **Average shot length:** {pacing['avg_shot_seconds']}s (median {pacing['median_shot_seconds']}s; range {pacing['min_shot_seconds']}s–{pacing['max_shot_seconds']}s)",
            f"- **Edit tempo:** {pacing['cuts_per_minute']} cuts/min",
            "",
            "| Shot | Time Range | Duration | Frame |",
            "|---:|---|---:|---|",
        ])
        for shot in pacing["shots"]:
            lines.append(
                f"| {shot['index']} | `{shot['start_timestamp']}` – `{shot['end_timestamp']}` "
                f"| {shot['duration_seconds']}s | `{shot['rel_path']}` |"
            )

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

    if contact_sheets:
        lines.extend(["", "## Contact Sheets (Quick Visual Overview)", ""])
        for sheet in contact_sheets:
            lines.append(
                f"### Sheet {sheet['index']:03d} — Frames `{sheet['start_frame']:05d}`–`{sheet['end_frame']:05d}` "
                f"(`{sheet['start_timestamp']}` to `{sheet['end_timestamp']}`)"
            )
            lines.append("")
            lines.append(f"![Sheet {sheet['index']:03d}]({sheet['rel_path']})")
            lines.append("")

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
    suffix = 0
    while True:
        name = f"{stamp}_{slug}" if suffix == 0 else f"{stamp}_{slug}_{suffix + 1}"
        candidate = (base_dir / name).resolve()
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            suffix += 1


def run_extract(
    source: str,
    out_dir: str = "./unspool-runs",
    preset: str = "tutorial",
    mode: str = "fps",
    fps: float = 1.0,
    scene_threshold: float = 0.25,
    max_frames: int = 0,
    width: int = 1024,
    max_height: int = 720,
    video_only: bool = False,
    concurrent_fragments: int = 8,
    start: float | None = None,
    end: float | None = None,
    timestamps: list[float] | None = None,
    dedup: bool = False,
    transcribe: str = "off",
    save_clip: bool = False,
    contact_sheet: bool = False,
    sheet_grid: tuple[int, int] = (4, 4),
    no_frames: bool = False,
    audio: bool = False,
    sub_langs: str = "en.*,en",
    cookies: str | None = None,
    cookies_from_browser: str | None = None,
    ffmpeg_threads: int = 0,
) -> dict:
    if fps <= 0:
        raise UnspoolError("--fps must be > 0.")
    if width < 0:
        raise UnspoolError("--width must be >= 0.")
    if max_height < 0:
        raise UnspoolError("--max-height must be >= 0.")
    if not 0.0 < scene_threshold < 1.0:
        raise UnspoolError("--scene-threshold must be between 0 and 1.")
    if start is not None and end is not None and end <= start:
        raise UnspoolError("--end must be greater than --start.")

    ffmpeg = require_binary("ffmpeg")
    ffprobe = require_binary("ffprobe")
    run_dir = make_run_dir(Path(out_dir).expanduser(), source)

    info: dict = {}
    vtt_path: Path | None = None
    try:
        if is_url(source):
            yt_dlp = require_binary("yt-dlp")
            video_path, info, vtt_path = download_video(
                yt_dlp,
                source,
                run_dir,
                sub_langs,
                max_height,
                video_only,
                concurrent_fragments,
                cookies,
                cookies_from_browser,
            )
        else:
            video_path = Path(source).expanduser().resolve()
            if not video_path.is_file():
                raise UnspoolError(f"Local file not found: {video_path}")
    except Exception:
        if run_dir.exists() and not any(run_dir.iterdir()):
            run_dir.rmdir()
        raise

    probe = probe_video(ffprobe, video_path)

    clip_path: Path | None = None
    if save_clip and (start is not None or end is not None):
        clip_path = trim_clip(ffmpeg, video_path, run_dir / "clip.mp4", start, end, ffmpeg_threads)

    cues: list[dict] = []
    transcript_path: Path | None = None
    transcript_source: str | None = None
    transcription_note: str | None = None
    if vtt_path is not None:
        raw_cues = parse_vtt_cues(vtt_path)
        transcript_path = run_dir / "transcript.txt"
        cues = write_transcript(raw_cues, transcript_path, start, end)
        transcript_source = "captions"

    audio_path: Path | None = None
    if (audio or not cues or transcribe != "off") and probe.get("audio_codec"):
        audio_path = extract_audio(ffmpeg, video_path, run_dir / "audio.mp3", start, end, ffmpeg_threads)

    if not cues and audio_path is not None and transcribe != "off":
        asr_vtt, used_backend, transcription_note = transcribe_audio_local(audio_path, run_dir, backend=transcribe)
        if asr_vtt is not None:
            raw_cues = parse_vtt_cues(asr_vtt)
            transcript_path = run_dir / "transcript.txt"
            cues = write_transcript(raw_cues, transcript_path, start, end)
            transcript_source = used_backend

    frames: list[dict] = []
    effective_mode = "timestamps" if timestamps else mode
    if not no_frames:
        if timestamps:
            frames = extract_timestamps(
                ffmpeg,
                video_path,
                run_dir / "frames",
                timestamps,
                width,
                ffmpeg_threads,
            )
        else:
            frames = extract_frames(
                ffmpeg,
                video_path,
                run_dir / "frames",
                mode,
                probe.get("video_codec"),
                start,
                end,
                fps,
                scene_threshold,
                max_frames,
                width,
                dedup=dedup,
                ffmpeg_threads=ffmpeg_threads,
            )

    contact_sheets: list[dict] = []
    if contact_sheet and frames:
        cols, rows = sheet_grid
        contact_sheets = build_contact_sheets(
            ffmpeg,
            ffprobe,
            run_dir / "frames",
            run_dir / "contact_sheets",
            frames,
            cols=cols,
            rows=rows,
            ffmpeg_threads=ffmpeg_threads,
        )

    pacing: dict | None = None
    if effective_mode == "scene" and frames:
        pacing = compute_pacing_stats(frames, probe.get("duration") or 0.0, start, end)

    chapters = extract_chapters(info)
    metadata = {
        "title": info.get("title") or video_path.stem,
        "uploader": info.get("uploader") or info.get("channel"),
        "platform": info.get("extractor_key") or info.get("extractor") or "local",
        "upload_date": info.get("upload_date"),
        "url": info.get("webpage_url") or source,
        "tags": info.get("tags") or [],
        "chapters": chapters,
        "description": (info.get("description") or "")[:3000],
        **probe,
    }

    markdown_path = write_training_markdown(
        run_dir / "video.md",
        metadata,
        cues,
        frames,
        contact_sheets,
        audio_path,
        effective_mode,
        preset=preset,
        pacing=pacing,
    )

    summary = {
        "ok": True,
        "preset": preset,
        "source": source,
        "run_dir": str(run_dir),
        "markdown_path": str(markdown_path),
        "video_path": str(video_path),
        "clip_path": str(clip_path) if clip_path else None,
        "audio_path": str(audio_path) if audio_path else None,
        "transcript_path": str(transcript_path) if transcript_path else None,
        "transcript_source": transcript_source,
        "transcription_note": transcription_note,
        "frames_dir": str(run_dir / "frames") if frames else None,
        "contact_sheets": contact_sheets,
        "extraction_mode": effective_mode,
        "dedup": dedup,
        "frame_count": len(frames),
        "chapter_count": len(chapters),
        "pacing": {k: v for k, v in pacing.items() if k != "shots"} if pacing else None,
        "metadata": metadata,
    }

    summary_path = run_dir / "summary.json"
    summary_path.write_text(
        json.dumps({**summary, "pacing": pacing, "frames": frames}, indent=2) + "\n",
        encoding="utf-8",
    )
    return {**summary, "summary_path": str(summary_path)}


def run_batch(sources: list[str], jobs: int = 3, **extract_kwargs) -> dict:
    """Process multiple sources concurrently with isolated per-video error handling."""
    workers = max(1, min(jobs, len(sources)))
    cpu_count = os.cpu_count() or 4
    per_job_threads = max(1, math.floor(cpu_count / workers)) if workers > 1 else 0
    extract_kwargs["ffmpeg_threads"] = per_job_threads

    ordered_results: list[dict | None] = [None] * len(sources)

    def worker(idx: int, src: str) -> tuple[int, dict]:
        try:
            return idx, run_extract(source=src, **extract_kwargs)
        except Exception as exc:  # noqa: BLE001
            return idx, {"ok": False, "source": src, "error": str(exc)}

    if workers == 1:
        for i, src in enumerate(sources):
            _, res = worker(i, src)
            ordered_results[i] = res
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(worker, i, src) for i, src in enumerate(sources)]
            for fut in as_completed(futures):
                idx, res = fut.result()
                ordered_results[idx] = res

    results = [r for r in ordered_results if r is not None]
    ok_count = sum(1 for r in results if r.get("ok"))
    return {
        "batch": True,
        "total": len(results),
        "ok_count": ok_count,
        "error_count": len(results) - ok_count,
        "jobs": workers,
        "results": results,
    }
