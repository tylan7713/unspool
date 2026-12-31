"""Self-update command and cached once-a-day update notice for unspool."""

from __future__ import annotations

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


def fetch_latest_version(tags_url: str = DEFAULT_TAGS_API, timeout: float = 1.5) -> str | None:
    req = urllib.request.Request(
        tags_url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": f"unspool/{__version__}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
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
        name = str(item.get("name") or "")
        parsed = parse_version(name)
        if parsed and (best_tuple is None or parsed > best_tuple):
            best_tuple = parsed
            best_str = ".".join(str(x) for x in parsed)
    return best_str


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
    try:
        path = _cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"checked_at": time.time(), "latest": latest}) + "\n",
            encoding="utf-8",
        )
    except OSError:
        # Silently ignore in read-only or sandboxed environments
        pass


def maybe_print_update_notice() -> None:
    """Print a single non-blocking stderr notice if a newer tag exists (checked at most once/24h)."""
    if os.environ.get("UNSPOOL_NO_UPDATE_CHECK") in ("1", "true", "TRUE"):
        return
    now = time.time()
    cache = _read_cache()
    checked_at = float(cache.get("checked_at") or 0.0)
    latest = cache.get("latest")

    if now - checked_at >= CHECK_INTERVAL_SECONDS:
        latest = fetch_latest_version(timeout=1.5)
        _write_cache(latest)

    if is_newer(latest, __version__):
        print(
            f"Note: unspool {__version__} -> {latest} available. Run 'unspool update' to upgrade.",
            file=sys.stderr,
        )


def _detect_install_command(repo_url: str) -> list[str]:
    target = f"git+{repo_url}"
    exe_str = str(Path(sys.executable).resolve())
    venv_dir = str((Path.home() / ".local" / "share" / "unspool" / "venv").resolve())

    if exe_str.startswith(venv_dir):
        return [sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", target]
    if "uv" in exe_str and (uv := shutil.which("uv")):
        return [uv, "tool", "install", "--force", target]
    if "pipx" in exe_str and (pipx := shutil.which("pipx")):
        return [pipx, "install", "--force", target]
    if uv := shutil.which("uv"):
        return [uv, "tool", "install", "--force", target]
    if pipx := shutil.which("pipx"):
        return [pipx, "install", "--force", target]
    return [sys.executable, "-m", "pip", "install", "--upgrade", target]


def run_update(check_only: bool = False, repo_url: str | None = None) -> int:
    repo = repo_url or os.environ.get("UNSPOOL_REPO") or DEFAULT_REPO
    latest = fetch_latest_version(timeout=5.0)
    if latest:
        _write_cache(latest)

    if check_only:
        if not latest:
            print(f"unspool {__version__} (could not reach GitHub to check for newer releases).")
            return 0
        if is_newer(latest, __version__):
            print(f"Update available: unspool {__version__} -> {latest}. Run 'unspool update' to upgrade.")
        else:
            print(f"unspool {__version__} is up to date (latest tag: {latest}).")
        return 0

    if latest and not is_newer(latest, __version__):
        print(f"unspool {__version__} is already at the latest release ({latest}). Reinstalling from {repo}...")
    elif latest:
        print(f"Updating unspool {__version__} -> {latest}...")
    else:
        print(f"Updating unspool from {repo}...")

    cmd = _detect_install_command(repo)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        print(f"Update failed (exit {proc.returncode}).", file=sys.stderr)
        return proc.returncode

    # Refresh installed AI agent skills using the freshly upgraded binary
    unspool_bin = shutil.which("unspool") or str(Path.home() / ".local" / "bin" / "unspool")
    if Path(unspool_bin).exists():
        subprocess.run([unspool_bin, "init-agent"], check=False)
        subprocess.run([unspool_bin, "--version"], check=False)
    return 0
