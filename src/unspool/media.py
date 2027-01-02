"""Media binary discovery, ffprobe, yt-dlp downloads, and shared utilities."""

from __future__ import annotations

import functools
import ipaddress
import json
import os
import platform
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse


class UnspoolError(RuntimeError):
    """Raised when a video extraction, zoom, or media operation fails."""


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


def require_binary(name: str) -> str:
    ensure_path()
    path = shutil.which(name)
    if not path:
        hints = install_hints([name])
        raise UnspoolError(f"'{name}' not found on PATH. Install it with: {hints.get('recommended')}")
    return path


def is_url(value: str) -> bool:
    if not value or value.startswith("-") or any(ch.isspace() or ord(ch) < 32 for ch in value):
        return False
    parsed = urlparse(value)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def is_safe_public_url(value: str) -> bool:
    """Validate an http(s) URL is not targeting loopback, link-local, or private network hosts."""
    if not is_url(value):
        return False
    parsed = urlparse(value)
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal")):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True
    return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified)


def inspect_video(
    source: str,
    *,
    cookies: str | None = None,
    cookies_from_browser: str | None = None,
) -> dict:
    """Zero-download metadata preview for a URL (via yt-dlp --dump-json) or local video file."""
    if is_url(source):
        yt_dlp = require_binary("yt-dlp")
        if cookies and cookies_from_browser:
            raise UnspoolError("Use either --cookies or --cookies-from-browser, not both.")
        cmd = [yt_dlp, "--no-playlist", "--dump-json", "--skip-download"]
        if cookies:
            cmd.extend(["--cookies", str(Path(cookies).expanduser().resolve())])
        elif cookies_from_browser:
            cmd.extend(["--cookies-from-browser", cookies_from_browser])
        cmd.extend(["--", source])
        proc = run_cmd(cmd, timeout=30.0)
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            raise UnspoolError(f"yt-dlp returned empty metadata for {source}")
        info = json.loads(lines[0])
        manual_langs = sorted((info.get("subtitles") or {}).keys())
        auto_langs = sorted((info.get("automatic_captions") or {}).keys())
        duration = round(float(info.get("duration") or 0.0), 2)
        chapters = extract_chapters(info)
        heatmap_peaks = extract_heatmap_peaks(info)
        return {
            "ok": True,
            "is_url": True,
            "source": source,
            "webpage_url": info.get("webpage_url") or source,
            "title": info.get("title") or "Untitled Video",
            "platform": info.get("extractor_key") or info.get("extractor") or "web",
            "uploader": info.get("uploader") or info.get("channel"),
            "upload_date": info.get("upload_date"),
            "duration_seconds": duration,
            "duration_timestamp": format_time(duration, include_ms=False),
            "width": info.get("width"),
            "height": info.get("height"),
            "source_fps": info.get("fps"),
            "view_count": info.get("view_count"),
            "like_count": info.get("like_count"),
            "has_manual_captions": bool(manual_langs),
            "manual_caption_langs": manual_langs[:20],
            "has_auto_captions": bool(auto_langs),
            "auto_caption_langs": auto_langs[:20],
            "chapter_count": len(chapters),
            "chapters": chapters,
            "heatmap_peaks": heatmap_peaks,
            "description": (info.get("description") or "")[:1500],
        }

    video_path = Path(source).expanduser().resolve()
    if not video_path.is_file():
        raise UnspoolError(f"Local file not found: {video_path}")
    ffprobe = require_binary("ffprobe")
    probe = probe_video(ffprobe, video_path)
    duration = float(probe.get("duration") or 0.0)
    sidecars = [
        p.name
        for ext in (".vtt", ".srt")
        for p in sorted(video_path.parent.glob(f"{video_path.stem}*{ext}"))
        if p.is_file()
    ]
    return {
        "ok": True,
        "is_url": False,
        "source": str(video_path),
        "title": video_path.stem,
        "platform": "local",
        "uploader": None,
        "upload_date": None,
        "duration_seconds": duration,
        "duration_timestamp": format_time(duration, include_ms=False),
        "width": probe.get("width"),
        "height": probe.get("height"),
        "source_fps": probe.get("source_fps"),
        "video_codec": probe.get("video_codec"),
        "audio_codec": probe.get("audio_codec"),
        "size_bytes": probe.get("size_bytes"),
        "has_manual_captions": bool(sidecars),
        "sidecar_subtitles": sidecars,
        "has_auto_captions": False,
        "chapter_count": 0,
        "chapters": [],
        "heatmap_peaks": [],
    }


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


_YAML_CTRL_RE = re.compile(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]")


def yaml_escape(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = _YAML_CTRL_RE.sub("", str(value).replace("\n", " ").replace("\r", " "))
    text = text.replace("\\", "\\\\").replace('"', '\\"').strip()
    return f'"{text}"'


def format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def _redact_cmd_for_log(cmd: list[str]) -> str:
    """Redact sensitive CLI flag arguments (e.g., --cookies, --proxy) before formatting errors."""
    sensitive_flags = {"--cookies", "--proxy"}
    out: list[str] = []
    redact_next = False
    for tok in cmd[:8]:
        if redact_next:
            out.append("<redacted>")
            redact_next = False
        elif tok in sensitive_flags:
            out.append(tok)
            redact_next = True
        else:
            out.append(tok)
    return " ".join(out)


def local_ffmpeg_input(video_path: Path) -> list[str]:
    """Return hardened local-file input args preventing ffmpeg protocol/flag smuggling."""
    return ["-protocol_whitelist", "file,pipe", "-i", str(video_path.expanduser().resolve())]


def run_cmd(cmd: list[str], timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise UnspoolError(f"Command timed out after {timeout}s: {_redact_cmd_for_log(cmd)}") from exc
    if result.returncode != 0:
        err = (result.stderr or result.stdout or "").strip()
        raise UnspoolError(f"Command failed ({result.returncode}): {_redact_cmd_for_log(cmd)}\n{err}")
    return result


@functools.lru_cache(maxsize=4)
def _available_hwaccels(ffmpeg: str) -> frozenset[str]:
    try:
        proc = subprocess.run([ffmpeg, "-hide_banner", "-hwaccels"], capture_output=True, text=True, timeout=5)
        if proc.returncode != 0:
            return frozenset()
        lines = [line.strip().lower() for line in proc.stdout.splitlines()]
        return frozenset(line for line in lines if line and not line.endswith(":"))
    except (OSError, subprocess.SubprocessError):
        return frozenset()


def detect_hwaccel(ffmpeg: str, video_codec: str | None) -> str | None:
    """Return a suitable ffmpeg hardware decode backend for the current OS and codec, or None."""
    codec = (video_codec or "").lower()
    if codec not in ("h264", "hevc", "vp9", "av1"):
        return None
    available = _available_hwaccels(ffmpeg)
    system = platform.system()
    if system == "Darwin" and codec in ("h264", "hevc") and "videotoolbox" in available:
        return "videotoolbox"
    if system == "Windows":
        for cand in ("d3d11va", "cuda", "dxva2"):
            if cand in available:
                return cand
    if system == "Linux":
        for cand in ("cuda", "vaapi"):
            if cand in available:
                return cand
    return None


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


def _format_download_section(start: float | None, end: float | None) -> str:
    s = f"{start:.3f}" if start is not None else "0"
    e = f"{end:.3f}" if end is not None else "inf"
    return f"*{s}-{e}"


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
    start: float | None = None,
    end: float | None = None,
) -> tuple[Path, dict, bool]:
    """Download video, info.json, and subtitles via yt-dlp.

    When start/end are specified, attempts slice-only downloading via
    `--download-sections` first and falls back cleanly to a full download if
    the extractor rejects section slicing.

    Returns (video_path, info_dict, was_sliced).
    """
    prefix = str(run_dir).replace("%", "%%")
    fmt = "bv*/b" if video_only else "bv*+ba/b"
    # yt-dlp `res:` measures the shorter edge min(width, height), so res:720 picks
    # 1280x720 on landscape YouTube AND 720x1280 on vertical Instagram Reels/Shorts.
    sort_spec = f"res:{max_height},vcodec:h264,ext:mp4" if max_height > 0 else "vcodec:h264,ext:mp4"

    if cookies and cookies_from_browser:
        raise UnspoolError("Use either --cookies or --cookies-from-browser, not both.")

    def build_cmd(use_sections: bool) -> list[str]:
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
        if use_sections:
            cmd.extend(["--download-sections", _format_download_section(start, end)])
        if cookies:
            cmd.extend(["--cookies", str(Path(cookies).expanduser().resolve())])
        elif cookies_from_browser:
            cmd.extend(["--cookies-from-browser", cookies_from_browser])
        cmd.extend(["--", url])
        return cmd

    want_sections = start is not None or end is not None
    was_sliced = False
    if want_sections:
        try:
            run_cmd(build_cmd(True))
            was_sliced = True
        except UnspoolError:
            # Clean any partial files and fall back to full download
            for leftover in run_dir.glob("video*"):
                leftover.unlink(missing_ok=True)
            run_cmd(build_cmd(False))
            was_sliced = False
    else:
        run_cmd(build_cmd(False))

    mp4_candidates = sorted(run_dir.glob("video*.mp4"))
    if not mp4_candidates:
        media_exts = {".mp4", ".mkv", ".webm", ".mov", ".m4v"}
        mp4_candidates = sorted(p for p in run_dir.iterdir() if p.suffix.lower() in media_exts)
    if not mp4_candidates:
        raise UnspoolError(f"yt-dlp finished but no video file was found in {run_dir}")
    video_path = mp4_candidates[0]

    info: dict = {}
    info_files = sorted(run_dir.glob("video*.info.json"))
    if info_files:
        try:
            info = json.loads(info_files[0].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            info = {}

    return video_path, info, was_sliced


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


def extract_heatmap_peaks(info: dict, top_n: int = 5, min_value: float = 0.5) -> list[dict]:
    """Extract top YouTube Most-Replayed heatmap peaks from yt-dlp info.json if present."""
    raw = info.get("heatmap") or []
    if not isinstance(raw, list) or not raw:
        return []
    candidates: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            start_s = float(item["start_time"])
            end_s = float(item["end_time"])
            val = float(item["value"])
        except (KeyError, TypeError, ValueError):  # noqa: S112
            continue
        if val >= min_value:
            candidates.append({"start_s": start_s, "end_s": end_s, "value": val})
    if not candidates:
        return []

    # Sort descending by intensity and suppress adjacent overlapping peaks (within 10s)
    candidates.sort(key=lambda c: c["value"], reverse=True)
    picked: list[dict] = []
    for c in candidates:
        mid = 0.5 * (c["start_s"] + c["end_s"])
        if any(abs(mid - p["mid_s"]) < 10.0 for p in picked):
            continue
        picked.append({
            "start_seconds": round(c["start_s"], 2),
            "end_seconds": round(c["end_s"], 2),
            "mid_s": mid,
            "timestamp": format_time(mid, include_ms=False),
            "intensity": round(c["value"], 3),
        })
        if len(picked) >= top_n:
            break

    picked.sort(key=lambda p: p["start_seconds"])
    return [{k: v for k, v in p.items() if k != "mid_s"} for p in picked]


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
    cmd.extend(local_ffmpeg_input(video_path))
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
    cmd.extend(local_ffmpeg_input(video_path))
    if end is not None:
        cmd.extend(["-t", f"{end - (start or 0.0):.3f}"])
    cmd.extend(["-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", str(out_path)])
    run_cmd(cmd)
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
