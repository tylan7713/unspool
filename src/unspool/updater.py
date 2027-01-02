"""PyPI-aware self-update command and cached once-a-day update notice for unspool."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__

PYPI_PACKAGE = "unspool-cli"
DEFAULT_PYPI_API = f"https://pypi.org/pypi/{PYPI_PACKAGE}/json"
DEFAULT_REPO = "https://github.com/tylan7713/unspool.git"
DEFAULT_TAGS_API = "https://api.github.com/repos/tylan7713/unspool/tags?per_page=10"
CHECK_INTERVAL_SECONDS = 24 * 60 * 60
SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


def parse_version(tag: str) -> tuple[int, int, int] | None:
    m = SEMVER_RE.match(tag.strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _cache_path() -> Path:
    return Path.home() / ".cache" / "unspool" / "update_check.json"


def _validate_https_url(url: str, label: str = "URL") -> str:
    cleaned = url.strip()
    if (
        not cleaned.startswith("https://")
        or any(ch.isspace() or ord(ch) < 32 for ch in cleaned)
        or len(cleaned) <= len("https://")
    ):
        raise ValueError(f"Invalid {label}: must be an https:// URL without whitespace ({url!r}).")
    return cleaned


def fetch_latest_pypi_version(pypi_url: str = DEFAULT_PYPI_API, timeout: float = 1.5) -> str | None:
    try:
        safe_url = _validate_https_url(pypi_url, "PyPI URL")
    except ValueError:
        return None
    req = urllib.request.Request(  # noqa: S310
        safe_url,
        headers={"Accept": "application/json", "User-Agent": f"unspool/{__version__}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (OSError, urllib.error.URLError, ValueError):
        return None
    version = str((data.get("info") or {}).get("version") or "").strip()
    parsed = parse_version(version)
    return ".".join(str(x) for x in parsed) if parsed else None


def fetch_latest_github_version(tags_url: str = DEFAULT_TAGS_API, timeout: float = 1.5) -> str | None:
    try:
        safe_url = _validate_https_url(tags_url, "GitHub tags URL")
    except ValueError:
        return None
    req = urllib.request.Request(  # noqa: S310
        safe_url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": f"unspool/{__version__}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (OSError, urllib.error.URLError, ValueError):
        return None

    if not isinstance(data, list):
        return None

    best_tuple: tuple[int, int, int] | None = None
    best_str: str | None = None
    for item in data:
        if not isinstance(item, dict):
            continue
        parsed = parse_version(str(item.get("name") or ""))
        if parsed and (best_tuple is None or parsed > best_tuple):
            best_tuple = parsed
            best_str = ".".join(str(x) for x in parsed)
    return best_str


def fetch_latest_version(timeout: float = 1.5, prefer_github: bool = False) -> str | None:
    if prefer_github:
        return fetch_latest_github_version(timeout=timeout) or fetch_latest_pypi_version(timeout=timeout)
    return fetch_latest_pypi_version(timeout=timeout) or fetch_latest_github_version(timeout=timeout)


def is_newer(latest: str | None, current: str = __version__) -> bool:
    if not latest:
        return False
    cur_t = parse_version(current)
    lat_t = parse_version(latest)
    return bool(cur_t and lat_t and lat_t > cur_t)


def _read_cache() -> dict:
    try:
        return json.loads(_cache_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_cache(latest: str | None) -> None:
    with contextlib.suppress(OSError):
        path = _cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"checked_at": time.time(), "latest": latest}) + "\n",
            encoding="utf-8",
        )


def maybe_print_update_notice() -> None:
    """Print a single non-blocking stderr notice if a newer release exists (at most once/24h)."""
    if os.environ.get("UNSPOOL_NO_UPDATE_CHECK") in ("1", "true", "TRUE"):
        return
    if os.environ.get("CI") or not sys.stderr.isatty():
        return
    now = time.time()
    cache = _read_cache()
    checked_at = float(cache.get("checked_at") or 0.0)
    latest = cache.get("latest")

    if now - checked_at >= CHECK_INTERVAL_SECONDS:
        latest = fetch_latest_version(timeout=0.75)
        _write_cache(latest)

    if is_newer(latest, __version__):
        print(
            f"Note: unspool {__version__} -> {latest} available. Run 'unspool update' to upgrade.",
            file=sys.stderr,
        )


def _detect_install_command(repo_url: str | None = None) -> list[str]:
    if repo_url:
        safe_repo = _validate_https_url(repo_url, "repository URL")
        target = f"git+{safe_repo}"
    else:
        target = PYPI_PACKAGE
    exe_str = str(Path(sys.executable).resolve())
    venv_dir = str((Path.home() / ".local" / "share" / "unspool" / "venv").resolve())

    if exe_str.startswith(venv_dir):
        return [sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", "--", target]
    if "uv" in exe_str and (uv := shutil.which("uv")):
        return [uv, "tool", "install", "--upgrade", "--force", target]
    if "pipx" in exe_str and (pipx := shutil.which("pipx")):
        return [pipx, "install", "--force", target]
    if uv := shutil.which("uv"):
        return [uv, "tool", "install", "--upgrade", "--force", target]
    if pipx := shutil.which("pipx"):
        return [pipx, "install", "--force", target]
    return [sys.executable, "-m", "pip", "install", "--upgrade", "--", target]


def run_update(check_only: bool = False, repo_url: str | None = None) -> int:
    effective_repo = repo_url or os.environ.get("UNSPOOL_REPO")
    if effective_repo:
        try:
            effective_repo = _validate_https_url(effective_repo, "repository URL")
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
    latest = fetch_latest_version(timeout=4.0, prefer_github=bool(effective_repo))
    if latest:
        _write_cache(latest)

    if check_only:
        if not latest:
            print(f"unspool {__version__} (could not reach PyPI/GitHub to check for newer releases).")
            return 0
        if is_newer(latest, __version__):
            print(f"Update available: unspool {__version__} -> {latest}. Run 'unspool update' to upgrade.")
        else:
            print(f"unspool {__version__} is up to date (latest: {latest}).")
        return 0

    source_label = effective_repo or f"PyPI ({PYPI_PACKAGE})"
    if latest and not is_newer(latest, __version__):
        print(f"unspool {__version__} is already at the latest release ({latest}). Reinstalling from {source_label}...")
    elif latest:
        print(f"Updating unspool {__version__} -> {latest} from {source_label}...")
    else:
        print(f"Updating unspool from {source_label}...")

    cmd = _detect_install_command(effective_repo)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        print(f"Update failed (exit {proc.returncode}).", file=sys.stderr)
        return proc.returncode

    unspool_bin = shutil.which("unspool") or str(Path.home() / ".local" / "bin" / "unspool")
    if Path(unspool_bin).exists():
        subprocess.run([unspool_bin, "init-agent"], check=False)
        subprocess.run([unspool_bin, "--version"], check=False)
    return 0
