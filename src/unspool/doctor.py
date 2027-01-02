"""Environment & dependency diagnostics (`unspool doctor`)."""

from __future__ import annotations

import platform
import re
import shutil
import sys
from datetime import date

from .media import ensure_path, get_version, install_hints
from .ocr import detect_ocr_backends

YTDLP_DATE_RE = re.compile(r"^(\d{4})\.(\d{2})\.(\d{2})")


def detect_transcribers() -> dict[str, str]:
    """Return available local speech-to-text binaries without requiring any."""
    ensure_path()
    candidates = ("mlx_whisper", "parakeet-mlx", "whisper", "whisper-cli", "whisper-cpp")
    return {name: path for name in candidates if (path := shutil.which(name))}


def detect_js_runtimes() -> dict[str, dict[str, str | None]]:
    """Detect JS runtimes (deno, node, bun) required by modern yt-dlp for YouTube challenges."""
    ensure_path()
    runtimes: dict[str, dict[str, str | None]] = {}
    for name, flag in (("deno", "--version"), ("node", "--version"), ("bun", "--version")):
        path = shutil.which(name)
        if path:
            runtimes[name] = {"path": path, "version": get_version(path, flag)}
    return runtimes


def check_yt_dlp_staleness(version_str: str | None, max_age_days: int = 45) -> dict | None:
    """Return staleness info if yt-dlp's YYYY.MM.DD release date is older than max_age_days."""
    if not version_str:
        return None
    m = YTDLP_DATE_RE.match(version_str.strip())
    if not m:
        return None
    try:
        rel_date = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None
    age_days = (date.today() - rel_date).days
    return {
        "release_date": rel_date.isoformat(),
        "age_days": age_days,
        "stale": age_days > max_age_days,
    }


def _detect_python_packages() -> dict[str, str | None]:
    import importlib.metadata

    versions: dict[str, str | None] = {}
    for mod_name, dist_name in (("PIL", "pillow"), ("numpy", "numpy"), ("mcp", "mcp")):
        try:
            mod = __import__(mod_name)
            ver = getattr(mod, "__version__", None)
            if not ver:
                try:
                    ver = importlib.metadata.version(dist_name)
                except importlib.metadata.PackageNotFoundError:
                    ver = "installed"
            versions[dist_name] = ver
        except ImportError:
            versions[dist_name] = None
    return versions


def check_dependencies() -> dict:
    ensure_path()
    bins = {
        "yt-dlp": ("--version", shutil.which("yt-dlp")),
        "ffmpeg": ("-version", shutil.which("ffmpeg")),
        "ffprobe": ("-version", shutil.which("ffprobe")),
    }
    found: dict[str, dict[str, str | None]] = {}
    missing: list[str] = []
    for name, (flag, path) in bins.items():
        if path:
            found[name] = {"path": path, "version": get_version(path, flag)}
        else:
            missing.append(name)

    js_runtimes = detect_js_runtimes()
    js_warning = (
        None
        if js_runtimes
        else "No JS runtime (deno, node, bun) found. Modern yt-dlp strongly recommends Deno for YouTube extraction (install via: brew install deno)."
    )
    yt_dlp_info = found.get("yt-dlp")
    yt_dlp_staleness = check_yt_dlp_staleness(yt_dlp_info["version"] if yt_dlp_info else None)

    return {
        "ok": len(missing) == 0,
        "python": sys.version.split()[0],
        "os": platform.system(),
        "found": found,
        "missing": missing,
        "packages": _detect_python_packages(),
        "js_runtimes": js_runtimes,
        "js_runtime_warning": js_warning,
        "yt_dlp_staleness": yt_dlp_staleness,
        "optional_transcribers": detect_transcribers(),
        "ocr_backends": detect_ocr_backends(),
        "install_hints": install_hints(missing),
    }
