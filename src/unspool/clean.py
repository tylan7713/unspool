"""Safe cleanup of raw media while protecting finished Markdown & hero visual assets."""

from __future__ import annotations

import contextlib
import os
import shutil
from pathlib import Path

from .media import UnspoolError, format_bytes

PROTECTED_NAMES = frozenset({
    "training.md",
    "reference.md",
    "hero_frames",
    "hero_clips",
    "movie_barcode.jpg",
})

# Markers proving a directory was produced by `unspool` (active or previously cleaned)
RUN_MARKER_NAMES = frozenset({
    "summary.json",
    "video.md",
    "training.md",
    "reference.md",
    "hero_frames",
    "hero_clips",
    "movie_barcode.jpg",
})

REMOVABLE_DIRS = frozenset({"frames", "contact_sheets", "zoom", "_asr"})
REMOVABLE_EXACT = frozenset({
    "clip.mp4",
    "audio.mp3",
    "video.md",
    "summary.json",
    "transcript.txt",
    "whisper.vtt",
    "whisper.srt",
})
REMOVABLE_PREFIXES = ("video.",)
REMOVABLE_EXTS = frozenset({".vtt", ".srt", ".mp4", ".mkv", ".webm", ".mov", ".m4v", ".part"})


def _is_forbidden_root(path: Path) -> bool:
    """Block filesystem roots and user home directories from ever being cleaned."""
    if path == path.parent:
        return True
    with contextlib.suppress(OSError):
        if path == Path.home().resolve():
            return True
    return False


def _has_run_marker(run_dir: Path) -> bool:
    return any((run_dir / marker).exists() for marker in RUN_MARKER_NAMES)


def _path_size(path: Path) -> int:
    if path.is_symlink():
        try:
            return path.lstat().st_size
        except OSError:
            return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for root, _dirs, files in os.walk(path, followlinks=False):
        for fname in files:
            fp = Path(root) / fname
            if fp.is_symlink():
                continue
            with contextlib.suppress(OSError):
                total += fp.stat().st_size
    return total


def clean_runs(
    targets: list[Path],
    dry_run: bool = False,
    force: bool = False,
    db_path: Path | None = None,
) -> dict:
    """Remove raw video, audio, frames, zoom scratch, contact sheets, and scaffold files
    while protecting finished Markdown (`training.md`, `reference.md`, custom notes),
    `hero_frames/`, `hero_clips/`, and `movie_barcode.jpg`.

    Refuses filesystem roots, home directory, and directories without an unspool run marker
    (unless `force=True` is passed). Never follows symlinks into external directories."""
    removed: list[str] = []
    preserved: list[str] = []
    freed_bytes = 0

    for run_dir in targets:
        resolved = run_dir.expanduser().resolve()
        if not resolved.is_dir():
            raise UnspoolError(f"Run directory not found: {resolved}")
        if _is_forbidden_root(resolved):
            raise UnspoolError(f"Refusing to clean protected root directory: {resolved}")
        if not force and not _has_run_marker(resolved):
            raise UnspoolError(
                f"Refusing to clean {resolved}: does not look like an unspool run directory "
                "(missing summary.json, video.md, training.md, or reference.md). Pass --force to override."
            )

        for entry in sorted(resolved.iterdir()):
            name = entry.name
            if name in PROTECTED_NAMES:
                preserved.append(str(entry))
                continue

            is_link = entry.is_symlink()
            is_real_dir = (not is_link) and entry.is_dir()
            is_real_file = (not is_link) and entry.is_file()

            should_remove = (
                (is_real_dir and name in REMOVABLE_DIRS)
                or (
                    is_link
                    and (
                        name in REMOVABLE_DIRS
                        or name in REMOVABLE_EXACT
                        or name.startswith(REMOVABLE_PREFIXES)
                    )
                )
                or (
                    is_real_file
                    and (
                        name in REMOVABLE_EXACT
                        or name.startswith(REMOVABLE_PREFIXES)
                        or entry.suffix.lower() in REMOVABLE_EXTS
                    )
                )
            )
            if should_remove:
                freed_bytes += _path_size(entry)
                removed.append(str(entry))
                if not dry_run:
                    if is_real_dir:
                        shutil.rmtree(entry)
                    else:
                        entry.unlink(missing_ok=True)
            else:
                preserved.append(str(entry))

        if not dry_run:
            # Refresh library index so cleaned runs stay searchable via notes/telemetry without stale video_path
            with contextlib.suppress(Exception):
                from .library import index_run

                index_run(resolved, db_path=db_path)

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
