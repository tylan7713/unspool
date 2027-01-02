"""Persistent SQLite FTS5 searchable video library and smart URL download cache."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import time
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from .media import VIDEO_EXTS, UnspoolError, is_url, resolve_display_title

_TRACKING_PARAMS = frozenset({
    "si",
    "igsh",
    "igshid",
    "feature",
    "pp",
    "t",
    "fbclid",
    "gclid",
    "ref",
    "ref_src",
    "s",
})
_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")
_IG_CODE_RE = re.compile(r"^/(?:reel|reels|p|tv)/([A-Za-z0-9_-]+)")
_HEX_RE = re.compile(r"^#?([0-9a-fA-F]{6})$")
_FTS_WORD_RE = re.compile(r'"([^"]+)"|([^\s]+)')


def default_library_db_path() -> Path:
    env_db = os.environ.get("UNSPOOL_LIBRARY_DB")
    if env_db:
        return Path(env_db).expanduser().resolve()
    return (Path.home() / ".local" / "share" / "unspool" / "library.db").resolve()


def canonical_source_key(
    source: str,
    info: dict | None = None,
) -> tuple[str, str | None, str | None]:
    """Normalize a URL or local file into `(source_key, platform, video_id)` for reliable caching."""
    src = (source or "").strip()
    if info and info.get("id") and (info.get("extractor_key") or info.get("extractor")):
        plat = str(info.get("extractor_key") or info.get("extractor")).strip().lower()
        vid_id = str(info["id"]).strip()
        if plat.startswith("youtube"):
            plat = "youtube"
        elif plat.startswith("instagram"):
            plat = "instagram"
        return f"{plat}:{vid_id}", plat, vid_id

    if is_url(src):
        parsed = urlparse(src)
        host = (parsed.hostname or "").lower()
        path = parsed.path or ""

        # YouTube canonical video ID
        if host in ("youtu.be", "www.youtu.be"):
            vid = path.strip("/").split("/")[0]
            if _YT_ID_RE.match(vid):
                return f"youtube:{vid}", "youtube", vid
        if host == "youtube.com" or host.endswith(".youtube.com"):
            qs = parse_qs(parsed.query)
            if "v" in qs and qs["v"] and _YT_ID_RE.match(qs["v"][0]):
                vid = qs["v"][0]
                return f"youtube:{vid}", "youtube", vid
            for prefix in ("/shorts/", "/embed/", "/live/"):
                if path.startswith(prefix):
                    vid = path[len(prefix) :].split("/")[0]
                    if _YT_ID_RE.match(vid):
                        return f"youtube:{vid}", "youtube", vid

        # Instagram Reel / Post canonical shortcode
        if host == "instagram.com" or host.endswith(".instagram.com"):
            m = _IG_CODE_RE.match(path)
            if m:
                code = m.group(1)
                return f"instagram:{code}", "instagram", code

        # Generic normalized URL (strip tracking params & fragment)
        qs = parse_qs(parsed.query, keep_blank_values=False)
        clean_qs = {
            k: v
            for k, v in sorted(qs.items())
            if k.lower() not in _TRACKING_PARAMS and not k.lower().startswith("utm_")
        }
        norm_url = urlunparse((
            parsed.scheme.lower(),
            host,
            path.rstrip("/") or "/",
            "",
            urlencode(clean_qs, doseq=True),
            "",
        ))
        digest = hashlib.sha256(norm_url.encode("utf-8")).hexdigest()[:20]
        return f"url:{digest}", host or "web", digest

    # Local file or directory
    p = Path(src).expanduser().resolve()
    try:
        st = p.stat()
        sig = f"{p}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        sig = str(p)
    digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:20]
    return f"file:{digest}", "local", digest


def _parse_hex_rgb(hex_color: str) -> tuple[int, int, int]:
    m = _HEX_RE.match(hex_color.strip())
    if not m:
        raise UnspoolError(f"Invalid HEX color {hex_color!r} (expected #RRGGBB, e.g. #C81D25).")
    val = m.group(1)
    return int(val[0:2], 16), int(val[2:4], 16), int(val[4:6], 16)


def _rgb_dist(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _build_fts_query(raw_query: str) -> str:
    """Safely convert an arbitrary user search string into a valid SQLite FTS5 MATCH expression."""
    terms: list[str] = []
    for m in _FTS_WORD_RE.finditer(raw_query.strip()):
        token = (m.group(1) or m.group(2) or "").strip()
        if not token:
            continue
        cleaned = token.replace('"', "").strip()
        if cleaned:
            terms.append(f'"{cleaned}"')
    return " ".join(terms)


def _open_db(db_path: Path | None = None) -> tuple[sqlite3.Connection, bool]:
    path = (db_path or default_library_db_path()).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_dir TEXT PRIMARY KEY,
            source_key TEXT,
            source_url TEXT,
            platform TEXT,
            video_id TEXT,
            title TEXT,
            creator TEXT,
            preset TEXT,
            extraction_mode TEXT,
            duration_seconds REAL,
            width INTEGER,
            height INTEGER,
            frame_count INTEGER,
            shot_count INTEGER,
            avg_shot_seconds REAL,
            median_shot_seconds REAL,
            cuts_per_minute REAL,
            estimated_bpm REAL,
            beat_alignment_pct REAL,
            dominant_motion TEXT,
            dominant_colors TEXT,
            warmth_label TEXT,
            contrast_label TEXT,
            saturation_label TEXT,
            video_path TEXT,
            info_json_path TEXT,
            has_training_md INTEGER DEFAULT 0,
            has_reference_md INTEGER DEFAULT 0,
            indexed_at REAL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_source_key ON runs(source_key)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_indexed_at ON runs(indexed_at DESC)")

    has_fts = True
    try:
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS runs_fts USING fts5(
                run_dir UNINDEXED,
                title,
                creator,
                tags,
                chapters,
                transcript,
                ocr_text,
                comments,
                notes_md,
                tokenize='unicode61'
            )
            """
        )
    except sqlite3.OperationalError:
        has_fts = False

    conn.commit()
    return conn, has_fts


def _read_text_limited(path: Path, max_chars: int = 120_000) -> str:
    if not path.is_file():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")[:max_chars]
    except OSError:
        return ""


def _parse_frontmatter(md_text: str) -> dict[str, str]:
    """Extract simple top-level key: value pairs from YAML frontmatter of cleaned notes."""
    if not md_text.startswith("---"):
        return {}
    end = md_text.find("\n---", 3)
    if end == -1:
        return {}
    out: dict[str, str] = {}
    for line in md_text[3:end].splitlines():
        if ":" not in line or line.startswith((" ", "\t", "-")):
            continue
        key, val = line.split(":", 1)
        out[key.strip()] = val.strip().strip('"').strip("'")
    return out


def index_run(run_dir: Path, *, db_path: Path | None = None) -> dict | None:
    """Index (or refresh) a single unspool run directory into the SQLite FTS5 library.

    Works on BOTH active runs (with `summary.json`) AND already-cleaned runs that retain
    `training.md` or `reference.md`.
    """
    resolved = run_dir.expanduser().resolve()
    if not resolved.is_dir():
        return None

    summary_path = resolved / "summary.json"
    training_path = resolved / "training.md"
    reference_path = resolved / "reference.md"
    has_training = training_path.is_file()
    has_reference = reference_path.is_file()

    if not summary_path.is_file() and not has_training and not has_reference:
        return None

    summary: dict = {}
    if summary_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

    meta = summary.get("metadata") or {}
    pacing = summary.get("pacing") or {}
    telemetry = summary.get("telemetry") or {}
    color = telemetry.get("color") or {}
    grade = color.get("grade") or {}
    audio = telemetry.get("audio") or {}
    ocr = summary.get("ocr") or {}

    notes_parts = [
        _read_text_limited(training_path, 80_000),
        _read_text_limited(reference_path, 80_000),
    ]
    notes_md = "\n\n".join(p for p in notes_parts if p).strip()

    # If cleaned run (no summary.json), recover metadata from frontmatter of reference.md / training.md
    fm = _parse_frontmatter(notes_md) if not summary else {}

    source_url = str(meta.get("url") or summary.get("source") or fm.get("source_url") or "")
    info_files = sorted(resolved.glob("*.info.json"))
    info_json_path = str(info_files[0]) if info_files else None
    raw_info: dict | None = None
    if info_files:
        with contextlib.suppress(OSError, ValueError):
            raw_info = json.loads(info_files[0].read_text(encoding="utf-8"))

    source_key, key_plat, video_id = canonical_source_key(source_url or str(resolved), info=raw_info)
    platform_name = str(meta.get("platform") or fm.get("platform") or key_plat or "local")
    raw_title = str(meta.get("title") or fm.get("title") or resolved.name)
    title = resolve_display_title(
        {"title": raw_title, "description": (raw_info or {}).get("description") or meta.get("description") or ""},
        fallback=resolved.name,
    )
    creator = str(meta.get("uploader") or fm.get("creator") or "") or None
    preset = str(summary.get("preset") or ("reference" if has_reference else "tutorial"))
    mode = str(summary.get("extraction_mode") or fm.get("extraction_mode") or "")

    def _to_float(val: object) -> float | None:
        if val is None or val == "" or val == "null":
            return None
        try:
            return float(val)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None

    def _to_int(val: object) -> int | None:
        if val is None or val == "" or val == "null":
            return None
        try:
            return int(float(val))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None

    duration_s = _to_float(meta.get("duration") if meta else fm.get("duration_seconds"))
    shot_count = _to_int(pacing.get("shot_count") if pacing else fm.get("shot_count"))
    avg_shot = _to_float(pacing.get("avg_shot_seconds") if pacing else fm.get("avg_shot_seconds"))
    med_shot = _to_float(pacing.get("median_shot_seconds") if pacing else fm.get("median_shot_seconds"))
    cpm = _to_float(pacing.get("cuts_per_minute") if pacing else fm.get("cuts_per_minute"))
    est_bpm = _to_float(audio.get("estimated_bpm") if audio else fm.get("estimated_bpm"))
    beat_pct = _to_float(audio.get("beat_alignment_pct") if audio else fm.get("beat_alignment_pct"))

    motion_breakdown = pacing.get("motion_breakdown") or {}
    dominant_motion = (
        max(motion_breakdown.items(), key=lambda kv: kv[1])[0]
        if motion_breakdown
        else None
    )

    palette_hexes = [
        str(sw["hex"]).upper()
        for sw in (color.get("palette") or [])
        if isinstance(sw, dict) and sw.get("hex")
    ][:8]

    # Verify full (non-sliced) video_path exists on disk before storing it for cache reuse
    vpath_raw = summary.get("video_path")
    video_path_str: str | None = None
    if vpath_raw and not summary.get("was_sliced"):
        vp = Path(vpath_raw)
        if vp.is_file() and vp.suffix.lower() in VIDEO_EXTS:
            video_path_str = str(vp.resolve())

    # Build FTS text columns
    tags_text = " ".join(str(t) for t in (meta.get("tags") or []))
    chapters_text = "\n".join(str(c.get("title") or "") for c in (meta.get("chapters") or []))
    transcript_text = _read_text_limited(resolved / "transcript.txt", 120_000)
    ocr_text = "\n".join(str(e.get("text") or "") for e in (ocr.get("unique_entries") or []))
    comments_text = "\n".join(str(c.get("text") or "") for c in (meta.get("comments") or []))

    now = time.time()
    conn, has_fts = _open_db(db_path)
    try:
        conn.execute(
            """
            INSERT INTO runs (
                run_dir, source_key, source_url, platform, video_id, title, creator,
                preset, extraction_mode, duration_seconds, width, height, frame_count,
                shot_count, avg_shot_seconds, median_shot_seconds, cuts_per_minute,
                estimated_bpm, beat_alignment_pct, dominant_motion, dominant_colors,
                warmth_label, contrast_label, saturation_label, video_path, info_json_path,
                has_training_md, has_reference_md, indexed_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?
            )
            ON CONFLICT(run_dir) DO UPDATE SET
                source_key=excluded.source_key,
                source_url=excluded.source_url,
                platform=excluded.platform,
                video_id=excluded.video_id,
                title=excluded.title,
                creator=excluded.creator,
                preset=excluded.preset,
                extraction_mode=excluded.extraction_mode,
                duration_seconds=COALESCE(excluded.duration_seconds, runs.duration_seconds),
                width=COALESCE(excluded.width, runs.width),
                height=COALESCE(excluded.height, runs.height),
                frame_count=COALESCE(excluded.frame_count, runs.frame_count),
                shot_count=COALESCE(excluded.shot_count, runs.shot_count),
                avg_shot_seconds=COALESCE(excluded.avg_shot_seconds, runs.avg_shot_seconds),
                median_shot_seconds=COALESCE(excluded.median_shot_seconds, runs.median_shot_seconds),
                cuts_per_minute=COALESCE(excluded.cuts_per_minute, runs.cuts_per_minute),
                estimated_bpm=COALESCE(excluded.estimated_bpm, runs.estimated_bpm),
                beat_alignment_pct=COALESCE(excluded.beat_alignment_pct, runs.beat_alignment_pct),
                dominant_motion=COALESCE(excluded.dominant_motion, runs.dominant_motion),
                dominant_colors=CASE WHEN excluded.dominant_colors != '[]' THEN excluded.dominant_colors ELSE runs.dominant_colors END,
                warmth_label=COALESCE(excluded.warmth_label, runs.warmth_label),
                contrast_label=COALESCE(excluded.contrast_label, runs.contrast_label),
                saturation_label=COALESCE(excluded.saturation_label, runs.saturation_label),
                video_path=excluded.video_path,
                info_json_path=excluded.info_json_path,
                has_training_md=excluded.has_training_md,
                has_reference_md=excluded.has_reference_md,
                indexed_at=excluded.indexed_at
            """,
            (
                str(resolved),
                source_key,
                source_url,
                platform_name,
                video_id,
                title,
                creator,
                preset,
                mode,
                duration_s,
                _to_int(meta.get("width")),
                _to_int(meta.get("height")),
                _to_int(summary.get("frame_count")),
                shot_count,
                avg_shot,
                med_shot,
                cpm,
                est_bpm,
                beat_pct,
                dominant_motion,
                json.dumps(palette_hexes),
                grade.get("warmth_label"),
                grade.get("contrast_label"),
                grade.get("saturation_label"),
                video_path_str,
                info_json_path,
                1 if has_training else 0,
                1 if has_reference else 0,
                now,
            ),
        )
        if has_fts:
            # Preserve previously indexed transcript/ocr/chapters if run was cleaned (no summary.json)
            if not summary:
                prev = conn.execute(
                    "SELECT tags, chapters, transcript, ocr_text, comments FROM runs_fts WHERE run_dir = ?",
                    (str(resolved),),
                ).fetchone()
                if prev:
                    tags_text = tags_text or str(prev["tags"] or "")
                    chapters_text = chapters_text or str(prev["chapters"] or "")
                    transcript_text = transcript_text or str(prev["transcript"] or "")
                    ocr_text = ocr_text or str(prev["ocr_text"] or "")
                    comments_text = comments_text or str(prev["comments"] or "")
            conn.execute("DELETE FROM runs_fts WHERE run_dir = ?", (str(resolved),))
            conn.execute(
                """
                INSERT INTO runs_fts (run_dir, title, creator, tags, chapters, transcript, ocr_text, comments, notes_md)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(resolved),
                    title,
                    creator or "",
                    tags_text,
                    chapters_text,
                    transcript_text,
                    ocr_text,
                    comments_text,
                    notes_md,
                ),
            )
        conn.commit()
    finally:
        conn.close()

    return {
        "run_dir": str(resolved),
        "source_key": source_key,
        "title": title,
        "preset": preset,
        "has_training_md": has_training,
        "has_reference_md": has_reference,
    }


_SKIP_INDEX_DIRS = frozenset({
    "frames",
    "zoom",
    "contact_sheets",
    "hero_frames",
    "hero_clips",
    "__pycache__",
})


def _is_run_dir(path: Path) -> bool:
    return (
        (path / "summary.json").is_file()
        or (path / "training.md").is_file()
        or (path / "reference.md").is_file()
    )


def index_directory(
    base_dir: Path,
    *,
    db_path: Path | None = None,
    prune: bool = False,
    max_depth: int = 6,
) -> dict:
    """Index all unspool run directories under `base_dir` (including nested trees) and optionally prune missing ones."""
    resolved = base_dir.expanduser().resolve()
    indexed: list[str] = []

    def _walk(cur: Path, depth: int) -> None:
        if depth > max_depth or not cur.is_dir() or cur.is_symlink():
            return
        if _is_run_dir(cur):
            res = index_run(cur, db_path=db_path)
            if res is not None:
                indexed.append(res["run_dir"])
            return
        try:
            children = sorted(cur.iterdir())
        except OSError:
            return
        for child in children:
            if not child.is_dir() or child.is_symlink():
                continue
            if child.name.startswith(".") or child.name in _SKIP_INDEX_DIRS:
                continue
            _walk(child, depth + 1)

    if resolved.is_dir():
        _walk(resolved, 0)

    pruned = prune_missing_runs(db_path=db_path) if prune else 0
    return {
        "ok": True,
        "db_path": str((db_path or default_library_db_path()).expanduser().resolve()),
        "indexed_count": len(indexed),
        "pruned_count": pruned,
        "indexed": indexed,
    }


def prune_missing_runs(*, db_path: Path | None = None) -> int:
    """Remove library rows whose run directories no longer exist on disk."""
    conn, has_fts = _open_db(db_path)
    removed = 0
    try:
        rows = conn.execute("SELECT run_dir FROM runs").fetchall()
        missing = [str(r["run_dir"]) for r in rows if not Path(str(r["run_dir"])).is_dir()]
        for rd in missing:
            conn.execute("DELETE FROM runs WHERE run_dir = ?", (rd,))
            if has_fts:
                conn.execute("DELETE FROM runs_fts WHERE run_dir = ?", (rd,))
            removed += 1
        conn.commit()
    finally:
        conn.close()
    return removed


def lookup_cached_media(
    source: str,
    *,
    db_path: Path | None = None,
    require_comments: bool = False,
) -> dict | None:
    """Find a reusable previously downloaded video (plus info.json & subtitles) for `source`."""
    if not is_url(source):
        return None
    source_key, _plat, _vid = canonical_source_key(source)
    path = (db_path or default_library_db_path()).expanduser().resolve()
    if not path.is_file():
        return None

    conn, _ = _open_db(path)
    try:
        rows = conn.execute(
            """
            SELECT run_dir, video_path, info_json_path
            FROM runs
            WHERE source_key = ? AND video_path IS NOT NULL
            ORDER BY indexed_at DESC
            LIMIT 10
            """,
            (source_key,),
        ).fetchall()
    finally:
        conn.close()

    for row in rows:
        cached_run = Path(str(row["run_dir"]))
        vpath = Path(str(row["video_path"]))
        if not (cached_run.is_dir() and vpath.is_file() and vpath.suffix.lower() in VIDEO_EXTS):
            continue
        info_path = Path(str(row["info_json_path"])) if row["info_json_path"] else None
        if info_path and not info_path.is_file():
            info_path = None
        if require_comments:
            if not info_path:
                continue
            try:
                info_data = json.loads(info_path.read_text(encoding="utf-8"))
                if not info_data.get("comments"):
                    continue
            except (OSError, ValueError):  # noqa: S112
                continue
        subs = sorted(p for p in cached_run.iterdir() if p.is_file() and p.suffix.lower() in (".vtt", ".srt"))
        return {
            "source_key": source_key,
            "cached_run_dir": cached_run,
            "video_path": vpath,
            "info_json_path": info_path,
            "subtitle_paths": subs,
        }
    return None


def materialize_cached_media(cached: dict, dest_run_dir: Path) -> tuple[Path, dict]:
    """Hard-link (or copy) cached video, info.json, and subtitles into `dest_run_dir` in milliseconds."""
    src_video: Path = cached["video_path"]
    dest_video = dest_run_dir / f"video{src_video.suffix.lower()}"
    try:
        os.link(src_video, dest_video)
    except OSError:
        shutil.copy2(src_video, dest_video)

    info: dict = {}
    src_info: Path | None = cached.get("info_json_path")
    if src_info and src_info.is_file():
        dest_info = dest_run_dir / src_info.name
        with contextlib.suppress(OSError):
            shutil.copy2(src_info, dest_info)
        with contextlib.suppress(OSError, ValueError):
            info = json.loads(src_info.read_text(encoding="utf-8"))

    for sub in cached.get("subtitle_paths") or []:
        if isinstance(sub, Path) and sub.is_file():
            with contextlib.suppress(OSError):
                shutil.copy2(sub, dest_run_dir / sub.name)

    return dest_video, info


def _row_to_dict(row: sqlite3.Row, snippet: str | None = None) -> dict:
    colors: list[str] = []
    with contextlib.suppress(ValueError, TypeError):
        colors = json.loads(row["dominant_colors"] or "[]")
    item = {
        "run_dir": row["run_dir"],
        "run_name": Path(row["run_dir"]).name,
        "source_key": row["source_key"],
        "source_url": row["source_url"],
        "platform": row["platform"],
        "title": row["title"],
        "creator": row["creator"],
        "preset": row["preset"],
        "extraction_mode": row["extraction_mode"],
        "duration_seconds": row["duration_seconds"],
        "width": row["width"],
        "height": row["height"],
        "frame_count": row["frame_count"],
        "shot_count": row["shot_count"],
        "avg_shot_seconds": row["avg_shot_seconds"],
        "median_shot_seconds": row["median_shot_seconds"],
        "cuts_per_minute": row["cuts_per_minute"],
        "estimated_bpm": row["estimated_bpm"],
        "beat_alignment_pct": row["beat_alignment_pct"],
        "dominant_motion": row["dominant_motion"],
        "dominant_colors": colors,
        "warmth_label": row["warmth_label"],
        "contrast_label": row["contrast_label"],
        "saturation_label": row["saturation_label"],
        "has_video": bool(row["video_path"] and Path(row["video_path"]).is_file()),
        "has_training_md": bool(row["has_training_md"]),
        "has_reference_md": bool(row["has_reference_md"]),
        "indexed_at": row["indexed_at"],
    }
    if snippet:
        item["match_snippet"] = snippet
    return item


def search_library(
    query: str | None = None,
    *,
    db_path: Path | None = None,
    preset: str | None = None,
    platform: str | None = None,
    min_cpm: float | None = None,
    max_cpm: float | None = None,
    min_bpm: float | None = None,
    max_bpm: float | None = None,
    min_beat_sync: float | None = None,
    motion: str | None = None,
    color_hex: str | None = None,
    color_tolerance: float = 60.0,
    has_notes: bool = False,
    limit: int = 20,
) -> dict:
    """Search the SQLite FTS5 video library by text query, creative telemetry filters, and HEX color."""
    target_rgb = _parse_hex_rgb(color_hex) if color_hex else None
    max_results = max(1, min(int(limit), 200))

    conn, has_fts = _open_db(db_path)
    try:
        fts_expr = _build_fts_query(query) if (query and query.strip()) else ""
        sql_limit = max_results * 5 if target_rgb else max_results
        filter_params = (
            preset,
            preset,
            platform,
            platform,
            min_cpm,
            min_cpm,
            max_cpm,
            max_cpm,
            min_bpm,
            min_bpm,
            max_bpm,
            max_bpm,
            min_beat_sync,
            min_beat_sync,
            motion,
            motion,
            1 if has_notes else 0,
        )

        if fts_expr and has_fts:
            rows = conn.execute(
                """
                SELECT r.*,
                COALESCE(
                  NULLIF(snippet(runs_fts, 8, '[', ']', '...', 12), ''),
                  NULLIF(snippet(runs_fts, 5, '[', ']', '...', 12), ''),
                  NULLIF(snippet(runs_fts, 6, '[', ']', '...', 12), ''),
                  NULLIF(snippet(runs_fts, 4, '[', ']', '...', 12), ''),
                  snippet(runs_fts, 1, '[', ']', '...', 12)
                ) AS match_snippet
                FROM runs_fts f
                JOIN runs r ON r.run_dir = f.run_dir
                WHERE runs_fts MATCH ?
                  AND (? IS NULL OR r.preset = ?)
                  AND (? IS NULL OR LOWER(r.platform) = LOWER(?))
                  AND (? IS NULL OR (r.cuts_per_minute IS NOT NULL AND r.cuts_per_minute >= ?))
                  AND (? IS NULL OR (r.cuts_per_minute IS NOT NULL AND r.cuts_per_minute <= ?))
                  AND (? IS NULL OR (r.estimated_bpm IS NOT NULL AND r.estimated_bpm >= ?))
                  AND (? IS NULL OR (r.estimated_bpm IS NOT NULL AND r.estimated_bpm <= ?))
                  AND (? IS NULL OR (r.beat_alignment_pct IS NOT NULL AND r.beat_alignment_pct >= ?))
                  AND (? IS NULL OR LOWER(r.dominant_motion) = LOWER(?))
                  AND (? = 0 OR r.has_training_md = 1 OR r.has_reference_md = 1)
                ORDER BY bm25(runs_fts), r.indexed_at DESC
                LIMIT ?
                """,
                (fts_expr, *filter_params, sql_limit),
            ).fetchall()
        else:
            like_q = f"%{query.strip()}%" if (query and query.strip()) else None
            rows = conn.execute(
                """
                SELECT r.*, NULL AS match_snippet
                FROM runs r
                WHERE (? IS NULL OR r.title LIKE ? OR r.creator LIKE ? OR r.source_url LIKE ?)
                  AND (? IS NULL OR r.preset = ?)
                  AND (? IS NULL OR LOWER(r.platform) = LOWER(?))
                  AND (? IS NULL OR (r.cuts_per_minute IS NOT NULL AND r.cuts_per_minute >= ?))
                  AND (? IS NULL OR (r.cuts_per_minute IS NOT NULL AND r.cuts_per_minute <= ?))
                  AND (? IS NULL OR (r.estimated_bpm IS NOT NULL AND r.estimated_bpm >= ?))
                  AND (? IS NULL OR (r.estimated_bpm IS NOT NULL AND r.estimated_bpm <= ?))
                  AND (? IS NULL OR (r.beat_alignment_pct IS NOT NULL AND r.beat_alignment_pct >= ?))
                  AND (? IS NULL OR LOWER(r.dominant_motion) = LOWER(?))
                  AND (? = 0 OR r.has_training_md = 1 OR r.has_reference_md = 1)
                ORDER BY r.indexed_at DESC
                LIMIT ?
                """,
                (like_q, like_q, like_q, like_q, *filter_params, sql_limit),
            ).fetchall()
    finally:
        conn.close()

    results: list[dict] = []
    for row in rows:
        item = _row_to_dict(row, snippet=row["match_snippet"])
        if target_rgb is not None:
            dists: list[float] = []
            for h in item["dominant_colors"]:
                with contextlib.suppress(UnspoolError):
                    dists.append(_rgb_dist(target_rgb, _parse_hex_rgb(h)))
            if not dists or min(dists) > color_tolerance:
                continue
            item["color_distance"] = round(min(dists), 1)
        results.append(item)
        if len(results) >= max_results:
            break

    if target_rgb is not None and not query:
        results.sort(key=lambda r: float(r.get("color_distance", 999.0)))

    return {
        "ok": True,
        "db_path": str((db_path or default_library_db_path()).expanduser().resolve()),
        "query": query,
        "count": len(results),
        "results": results,
    }


def list_library(
    *,
    db_path: Path | None = None,
    preset: str | None = None,
    platform: str | None = None,
    has_notes: bool = False,
    limit: int = 20,
) -> dict:
    """List recently indexed runs from the video library."""
    return search_library(
        query=None,
        db_path=db_path,
        preset=preset,
        platform=platform,
        has_notes=has_notes,
        limit=limit,
    )
