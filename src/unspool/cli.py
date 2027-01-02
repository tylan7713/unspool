"""Command-line interface for unspool."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .agents import (
    AGENT_PROMPT,
    build_mcp_server_config,
    format_mcp_setup_instructions,
    install_agent_skills,
    known_agent_targets,
    uninstall_agent_skills,
)
from .clean import clean_runs
from .compare import compare_runs
from .core import run_batch, run_extract
from .doctor import check_dependencies
from .library import index_directory, index_run, list_library, prune_missing_runs, search_library
from .media import UnspoolError, expand_playlist, format_time, inspect_video, is_url, parse_time
from .updater import maybe_print_update_notice, run_update
from .zoom import parse_shot_list, parse_time_range, run_zoom

SUBCOMMANDS = {"extract", "inspect", "zoom", "compare", "list", "search", "index", "mcp", "clean", "update", "doctor", "init-agent", "prompt"}


def _time_arg(value: str) -> float:
    try:
        return parse_time(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _timestamps_arg(value: str) -> list[float]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("--timestamps requires at least one timestamp (e.g. 0:12,0:34.5,1:08)")
    return [_time_arg(p) for p in parts]


def _shots_arg(value: str) -> list[int]:
    try:
        return parse_shot_list(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _range_arg(value: str) -> tuple[float, float]:
    try:
        return parse_time_range(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _grid_arg(value: str) -> tuple[int, int]:
    parts = value.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Invalid grid {value!r} (expected COLSxROWS, e.g. 4x4)")
    try:
        cols, rows = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid grid {value!r}") from exc
    if cols <= 0 or rows <= 0:
        raise argparse.ArgumentTypeError("Grid dimensions must be positive.")
    return cols, rows


def add_extract_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("sources", nargs="*", help="One or more YouTube/Instagram URLs or local video paths")
    parser.add_argument(
        "--from-file",
        help="Read additional URLs/paths from a text file (one per line; blank lines and # comments ignored)",
    )
    parser.add_argument(
        "--playlist",
        action="store_true",
        help="Expand YouTube playlist URLs into individual videos and process them in parallel",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=3,
        help="Max parallel videos when processing multiple sources (default: 3)",
    )
    parser.add_argument(
        "--out-dir",
        default="./unspool-runs",
        help="Parent directory for output runs (default: ./unspool-runs)",
    )
    parser.add_argument(
        "--preset",
        choices=("tutorial", "reference"),
        default="tutorial",
        help="Workflow preset: 'tutorial' (default) or 'reference' (clean-shot scene cuts + creative telemetry + waveform contact sheets)",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "fps", "scene", "keyframes", "smart"),
        default=None,
        help="Frame mode: 'all', 'fps', 'scene' (cuts + pacing), 'keyframes', or 'smart' (adaptive token-budget sampling)",
    )
    parser.add_argument("--fps", type=float, default=1.0, help="Frames/sec for --mode fps (default: 1.0)")
    parser.add_argument(
        "--budget",
        type=int,
        default=0,
        help="Target frame budget for adaptive smart sampling (balances cuts, chapters, heatmap peaks & gap fills)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="When processing multiple videos, auto-generate comparison.md + comparison_board.jpg across all completed runs",
    )
    parser.add_argument(
        "--scene-threshold",
        type=float,
        default=0.25,
        help="Scene threshold 0..1 for --mode scene (default: 0.25)",
    )
    parser.add_argument(
        "--shot-frame",
        choices=("sharpest", "midpoint", "cut"),
        default="sharpest",
        help="Which frame represents each shot in --mode scene (default: sharpest)",
    )
    parser.add_argument(
        "--telemetry",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable creative telemetry (HEX palettes, movie_barcode.jpg, BPM & beat-sync, motion; default: on for --preset reference)",
    )
    parser.add_argument(
        "--timestamps",
        type=_timestamps_arg,
        help="Fast-seek exact comma-separated timestamps only (e.g. 0:12,0:34.5,1:08)",
    )
    parser.add_argument(
        "--dedup",
        action="store_true",
        help="Drop near-identical consecutive frames using ffmpeg mpdecimate (great for slides & talking heads)",
    )
    parser.add_argument(
        "--ocr",
        nargs="?",
        const="auto",
        default="off",
        choices=("off", "auto", "vision", "tesseract"),
        help="Extract on-screen text from frames (zero-install macOS Apple Vision or tesseract)",
    )
    parser.add_argument(
        "--autocrop",
        action="store_true",
        help="Auto-detect and remove black letterboxing/pillarboxing bars via ffmpeg cropdetect",
    )
    parser.add_argument(
        "--sponsorblock",
        choices=("off", "mark", "remove"),
        default="off",
        help="YouTube SponsorBlock mode: 'mark' segments in metadata or 'remove' sponsors/promos",
    )
    parser.add_argument("--skip-sponsors", action="store_true", help="Shorthand for --sponsorblock remove")
    parser.add_argument("--mark-sponsors", action="store_true", help="Shorthand for --sponsorblock mark")
    parser.add_argument(
        "--comments",
        type=int,
        default=0,
        help="Fetch top & pinned YouTube comments (e.g. --comments 15) into video.md & summary.json",
    )
    parser.add_argument(
        "--carousel",
        action="store_true",
        help="Download all slides of multi-item Instagram carousels / mixed photo+video posts",
    )
    parser.add_argument(
        "--cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse previously downloaded cached video for the same URL when available (use --no-cache to force redownload)",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Optional custom SQLite library DB path (default: ~/.local/share/unspool/library.db)",
    )
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame cap (default: 0 = unlimited)")
    parser.add_argument(
        "--width",
        type=int,
        default=1024,
        help="Output frame width in px; 0 keeps original resolution (default: 1024)",
    )
    parser.add_argument(
        "--max-height",
        type=int,
        default=720,
        help="Max short-edge resolution in px (720 = 1280x720 landscape or 720x1280 vertical Reels); 0 = full original (default: 720)",
    )
    parser.add_argument(
        "--video-only",
        action="store_true",
        help="Skip downloading audio track (faster when captions are already available)",
    )
    parser.add_argument(
        "--concurrent-fragments",
        type=int,
        default=8,
        help="Parallel fragment downloads per video for yt-dlp (default: 8)",
    )
    parser.add_argument("--start", type=_time_arg, help="Start time (SS, MM:SS, or HH:MM:SS)")
    parser.add_argument("--end", type=_time_arg, help="End time (SS, MM:SS, or HH:MM:SS)")
    parser.add_argument("--save-clip", action="store_true", help="Also save a trimmed clip.mp4 when --start/--end are set")
    parser.add_argument(
        "--contact-sheet",
        action="store_true",
        help="Generate upgraded contact sheets with timestamp badges, shot metadata, color swatches & waveform strip",
    )
    parser.add_argument(
        "--sheet-grid",
        type=_grid_arg,
        default=None,
        help="Contact sheet grid COLSxROWS (default: auto aspect-aware, e.g. 5x2 for 9:16 Reels, 4x4 for 16:9)",
    )
    parser.add_argument(
        "--tile-width",
        type=int,
        default=384,
        help="Contact sheet tile width in px (default: 384)",
    )
    parser.add_argument(
        "--sheet-format",
        choices=("jpg", "webp"),
        default="jpg",
        help="Contact sheet image format: jpg or webp (default: jpg)",
    )
    parser.add_argument("--no-frames", action="store_true", help="Skip frame extraction")
    parser.add_argument(
        "--audio",
        action="store_true",
        help="Always extract 16kHz mono audio.mp3 (auto-extracted when no captions exist)",
    )
    parser.add_argument(
        "--transcribe",
        nargs="?",
        const="auto",
        default="off",
        choices=("off", "auto", "mlx_whisper", "parakeet-mlx", "whisper", "whisper-cli", "whisper-cpp"),
        help="Run a local ASR binary when captions are missing (auto-detects mlx_whisper, parakeet-mlx, whisper, whisper-cli)",
    )
    parser.add_argument("--sub-langs", default="en.*,en", help="Subtitle languages for yt-dlp (default: en.*,en)")
    parser.add_argument("--cookies", help="Path to Netscape cookies.txt for login-gated videos")
    parser.add_argument(
        "--cookies-from-browser",
        help="Browser for yt-dlp cookies (chrome, safari, firefox, brave, edge)",
    )


def _load_sources(args: argparse.Namespace) -> list[str]:
    items = list(args.sources or [])
    if args.from_file:
        path = Path(args.from_file).expanduser().resolve()
        if not path.is_file():
            sys.exit(f"Error: --from-file not found: {path}")
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#"):
                items.append(line)
    if not items:
        sys.exit("Error: Provide at least one video URL/path or --from-file.")

    if args.playlist:
        expanded: list[str] = []
        for item in items:
            if is_url(item):
                expanded.extend(expand_playlist(item, args.cookies, args.cookies_from_browser))
            else:
                expanded.append(item)
        items = expanded
    return items


def cmd_doctor(args: argparse.Namespace) -> int:
    report = check_dependencies()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        if report["ok"]:
            print("unspool doctor: OK")
            for name, info in report["found"].items():
                print(f"  - {name}: {info['path']} ({info['version']})")
        else:
            print(f"Missing dependencies: {', '.join(report['missing'])}")
            print(f"Install with: {report['install_hints'].get('recommended')}")

        pkgs = report.get("packages") or {}
        if pkgs:
            pkg_line = ", ".join(f"{k}={v or 'missing'}" for k, v in pkgs.items())
            print(f"Python packages: {pkg_line}")

        js_rt = report.get("js_runtimes") or {}
        if js_rt:
            print("JS runtimes (YouTube yt-dlp challenges):")
            for name, info in js_rt.items():
                print(f"  - {name}: {info['path']} ({info['version']})")
        elif report.get("js_runtime_warning"):
            print(f"Warning: {report['js_runtime_warning']}")

        stale = report.get("yt_dlp_staleness") or {}
        if stale.get("stale"):
            print(
                f"Note: yt-dlp release {stale['release_date']} is {stale['age_days']} days old; "
                "consider running `brew upgrade yt-dlp` or `yt-dlp -U`."
            )

        transcribers = report.get("optional_transcribers") or {}
        if transcribers:
            print("Optional local transcribers:")
            for name, path in transcribers.items():
                print(f"  - {name}: {path}")
        else:
            print("Optional local transcribers: none detected (audio.mp3 is still extracted for multimodal agents)")

        ocr_backends = report.get("ocr_backends") or {}
        if ocr_backends:
            print("Optional local OCR backends (--ocr):")
            for name, path in ocr_backends.items():
                print(f"  - {name}: {path}")
        else:
            print("Optional local OCR backends: none detected (install tesseract for --ocr)")
    return 0 if report["ok"] else 2


def cmd_clean(args: argparse.Namespace) -> int:
    targets: list[Path] = [Path(t) for t in (args.targets or [])]
    if args.all:
        base = Path(args.out_dir).expanduser().resolve()
        if not base.is_dir():
            sys.exit(f"Error: Output directory not found: {base}")
        targets.extend(sorted(p for p in base.iterdir() if p.is_dir()))
    if not targets:
        sys.exit("Error: Pass one or more run directories, or use --all (with optional --out-dir).")
    try:
        result = clean_runs(targets, dry_run=args.dry_run, force=args.force)
    except UnspoolError as exc:
        sys.exit(f"Error: {exc}")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        verb = "Would free" if args.dry_run else "Freed"
        print(
            f"{verb} {result['freed_human']} across {result['runs_cleaned']} run(s) "
            f"({result['removed_count']} item(s) removed; {len(result['preserved'])} preserved)."
        )
    return 0


def cmd_zoom(args: argparse.Namespace) -> int:
    start_s = args.start
    end_s = args.end
    if args.range is not None:
        if start_s is not None or end_s is not None:
            sys.exit("Error: Use either --range START-END or --start/--end, not both.")
        start_s, end_s = args.range

    shot_nums: list[int] = list(args.shots or [])
    if args.shot is not None and args.shot not in shot_nums:
        shot_nums.append(args.shot)

    try:
        result = run_zoom(
            args.run_dir,
            timestamps=args.timestamps,
            shots=shot_nums or None,
            start=start_s,
            end=end_s,
            fps=args.fps,
            all_frames=args.all_frames,
            width=args.width,
            clip_format=args.clip,
            clip_fps=args.clip_fps,
            clip_width=args.clip_width,
            hero=args.hero,
        )
    except UnspoolError as exc:
        sys.exit(f"Error: {exc}")
    print(json.dumps(result, indent=2))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    try:
        data = inspect_video(
            args.source,
            cookies=args.cookies,
            cookies_from_browser=args.cookies_from_browser,
        )
    except UnspoolError as exc:
        sys.exit(f"Error: {exc}")
    print(json.dumps(data, indent=2))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    targets: list[Path] = [Path(t) for t in (args.targets or [])]
    if args.all:
        base = Path(args.out_dir).expanduser().resolve()
        if not base.is_dir():
            sys.exit(f"Error: Output directory not found: {base}")
        targets.extend(sorted(p for p in base.iterdir() if p.is_dir()))
    if len(targets) < 2:
        sys.exit("Error: Pass at least 2 run directories, or use --all (with optional --out-dir).")

    out_md = Path(args.out) if args.out else None
    board = Path(args.board) if args.board else None
    try:
        result = compare_runs(
            targets,
            out_markdown=out_md,
            board_path=board,
            render_board=not args.no_board,
            preset_filter=args.preset,
        )
    except UnspoolError as exc:
        sys.exit(f"Error: {exc}")

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Compared {result['video_count']} video(s):")
        print(f"  - Markdown: {result['markdown_path']}")
        if result.get("board_path"):
            print(f"  - Board:    {result['board_path']}")
    return 0


def _print_library_rows(items: list[dict]) -> None:
    if not items:
        print("No matching runs found in library.")
        return
    for idx, r in enumerate(items, start=1):
        dur = format_time(float(r["duration_seconds"]), include_ms=False) if r.get("duration_seconds") else "—"
        bits = [r.get("preset") or "tutorial", r.get("platform") or "local", dur]
        if r.get("cuts_per_minute") is not None:
            bits.append(f"{r['cuts_per_minute']} cpm")
        if r.get("estimated_bpm") is not None:
            bits.append(f"{r['estimated_bpm']:.0f} BPM")
        if r.get("beat_alignment_pct") is not None:
            bits.append(f"{r['beat_alignment_pct']:.0f}% beat")
        notes: list[str] = []
        if r.get("has_training_md"):
            notes.append("training.md")
        if r.get("has_reference_md"):
            notes.append("reference.md")
        if notes:
            bits.append("+".join(notes))
        colors = " ".join((r.get("dominant_colors") or [])[:3])
        if colors:
            bits.append(colors)
        print(f"{idx:2d}. {r['title']}  ({' | '.join(bits)})")
        print(f"    {r['run_dir']}")
        if r.get("match_snippet"):
            print(f"    match: {r['match_snippet']}")


def cmd_list(args: argparse.Namespace) -> int:
    db_path = Path(args.db) if args.db else None
    if args.sync_dir:
        index_directory(Path(args.sync_dir), db_path=db_path)
    result = list_library(
        db_path=db_path,
        preset=args.preset,
        platform=args.platform,
        has_notes=args.has_notes,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        _print_library_rows(result["results"])
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    db_path = Path(args.db) if args.db else None
    if args.sync_dir:
        index_directory(Path(args.sync_dir), db_path=db_path)
    try:
        result = search_library(
            query=args.query,
            db_path=db_path,
            preset=args.preset,
            platform=args.platform,
            min_cpm=args.min_cpm,
            max_cpm=args.max_cpm,
            min_bpm=args.min_bpm,
            max_bpm=args.max_bpm,
            min_beat_sync=args.min_beat_sync,
            motion=args.motion,
            color_hex=args.color,
            has_notes=args.has_notes,
            limit=args.limit,
        )
    except UnspoolError as exc:
        sys.exit(f"Error: {exc}")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        _print_library_rows(result["results"])
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    db_path = Path(args.db) if args.db else None
    indexed: list[str] = []
    for target in args.targets or []:
        res = index_run(Path(target), db_path=db_path)
        if res is not None:
            indexed.append(res["run_dir"])
    if args.all or not args.targets:
        dir_res = index_directory(Path(args.out_dir), db_path=db_path, prune=False)
        indexed.extend(d for d in dir_res["indexed"] if d not in indexed)
    pruned = prune_missing_runs(db_path=db_path) if args.prune else 0
    payload = {
        "ok": True,
        "indexed_count": len(indexed),
        "pruned_count": pruned,
        "indexed": indexed,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Indexed {len(indexed)} run(s) (pruned {pruned} missing).")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp_server import run_mcp_server

    run_mcp_server(
        out_dir=args.out_dir,
        allowed_local_dirs=args.allow_local_dir or None,
    )
    return 0


def cmd_init_agent(args: argparse.Namespace) -> int:
    if args.mcp_json:
        print(json.dumps(build_mcp_server_config(args.mcp_out_dir), indent=2))
        return 0

    if args.mcp:
        print(format_mcp_setup_instructions(args.mcp_out_dir))
        return 0

    if args.list:
        for row in known_agent_targets():
            status = "installed" if row["installed"] else ("detected" if row["detected"] else "not detected")
            print(f"[{status:12}] {row['label']} -> {row['skill_path']}")
        return 0

    if args.uninstall:
        removed = uninstall_agent_skills(project=args.project, target=args.target)
        if not removed:
            print("No installed unspool agent skills found to remove.")
        else:
            for p in removed:
                print(f"Removed agent skill -> {p}")
        return 0

    written = install_agent_skills(
        project=args.project,
        target=args.target,
        install_all=args.all,
    )
    for target in written:
        print(f"Installed agent skill -> {target}")
    return 0


def cmd_prompt(_args: argparse.Namespace) -> int:
    print(AGENT_PROMPT.strip())
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    return run_update(check_only=args.check, repo_url=args.repo)


def cmd_extract(args: argparse.Namespace) -> int:
    sources = _load_sources(args)
    resolved_mode = (
        "smart"
        if args.budget > 0 and args.mode is None
        else (args.mode if args.mode is not None else ("scene" if args.preset == "reference" else "fps"))
    )
    resolved_contact_sheet = args.contact_sheet or (
        (args.preset == "reference" or resolved_mode == "smart") and not args.timestamps
    )
    resolved_sponsorblock = (
        "remove"
        if args.skip_sponsors
        else ("mark" if args.mark_sponsors else args.sponsorblock)
    )
    common_kwargs = dict(
        out_dir=args.out_dir,
        preset=args.preset,
        mode=resolved_mode,
        fps=args.fps,
        budget=args.budget,
        scene_threshold=args.scene_threshold,
        shot_frame=args.shot_frame,
        telemetry=args.telemetry,
        max_frames=args.max_frames,
        width=args.width,
        max_height=args.max_height,
        video_only=args.video_only,
        concurrent_fragments=args.concurrent_fragments,
        start=args.start,
        end=args.end,
        timestamps=args.timestamps,
        dedup=args.dedup,
        ocr=args.ocr,
        autocrop=args.autocrop,
        sponsorblock=resolved_sponsorblock,
        comments=args.comments,
        carousel=args.carousel,
        use_cache=args.cache,
        library_db=args.db,
        transcribe=args.transcribe,
        save_clip=args.save_clip,
        contact_sheet=resolved_contact_sheet,
        sheet_grid=args.sheet_grid,
        tile_width=args.tile_width,
        sheet_format=args.sheet_format,
        no_frames=args.no_frames,
        audio=args.audio,
        sub_langs=args.sub_langs,
        cookies=args.cookies,
        cookies_from_browser=args.cookies_from_browser,
    )

    if len(sources) == 1 and not args.playlist and not args.from_file:
        try:
            result = run_extract(source=sources[0], **common_kwargs)
        except UnspoolError as exc:
            sys.exit(f"Error: {exc}")
        print(json.dumps(result, indent=2))
        return 0

    batch_result = run_batch(sources=sources, jobs=args.jobs, compare=args.compare, **common_kwargs)
    print(json.dumps(batch_result, indent=2))
    return 0 if batch_result["error_count"] == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="unspool",
        description=(
            "Agent-native video eye: unspool YouTube, Instagram, and local videos into "
            "clean-shot visuals, creative telemetry (HEX palettes, movie barcode, BPM & beat-sync, "
            "motion), upgraded waveform contact sheets, zoom clips, and Markdown."
        ),
        epilog=(
            "Shorthand: `unspool <URL1> [URL2 ...] [extract options]` runs `extract` directly.\n"
            "Examples:\n"
            "  unspool doctor\n"
            "  unspool init-agent\n"
            "  unspool init-agent --mcp\n"
            "  unspool inspect \"https://www.youtube.com/watch?v=...\"\n"
            "  unspool \"https://www.instagram.com/reel/...\" --preset reference\n"
            "  unspool \"https://www.youtube.com/watch?v=...\" --budget 24 --contact-sheet\n"
            "  unspool \"<url1>\" \"<url2>\" \"<url3>\" --jobs 3 --preset reference --compare\n"
            "  unspool compare --all --out-dir ./unspool-runs\n"
            "  unspool list --preset reference\n"
            "  unspool search \"whip pan\" --min-cpm 25 --color \"#C81D25\"\n"
            "  unspool zoom \"<run_dir>\" --timestamps 0:12,0:34.5\n"
            "  unspool zoom \"<run_dir>\" --range 0:04-0:07 --clip webp --hero\n"
            "  unspool mcp --out-dir ./unspool-runs\n"
            "  unspool clean --all\n"
            "  unspool update"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command")

    p_extract = sub.add_parser("extract", help="Download one or more videos and extract frames/telemetry/Markdown")
    add_extract_args(p_extract)
    p_extract.set_defaults(func=cmd_extract)

    p_inspect = sub.add_parser(
        "inspect",
        help="Zero-download preview of a URL or local video (duration, chapters, YouTube heatmap, captions)",
    )
    p_inspect.add_argument("source", help="YouTube/Instagram/web URL or local video path")
    p_inspect.add_argument("--cookies", help="Path to Netscape cookies.txt for login-gated videos")
    p_inspect.add_argument("--cookies-from-browser", help="Browser for yt-dlp cookies (chrome, safari, firefox, brave, edge)")
    p_inspect.set_defaults(func=cmd_inspect)

    p_mcp = sub.add_parser(
        "mcp",
        help="Run the native Model Context Protocol (MCP) stdio server returning live ImageContent & JSON telemetry",
    )
    p_mcp.add_argument(
        "--out-dir",
        default="./unspool-runs",
        help="Confined root directory for MCP video runs, zooms, and cleanup (default: ./unspool-runs)",
    )
    p_mcp.add_argument(
        "--allow-local-dir",
        action="append",
        default=[],
        help="Additional local directory allowed as a video source in MCP mode (repeatable)",
    )
    p_mcp.set_defaults(func=cmd_mcp)

    p_zoom = sub.add_parser(
        "zoom",
        help="Inspect exact timestamps, shots, dense transition frames, or looping WebP/GIF/MP4 clips inside an existing run",
    )
    p_zoom.add_argument("run_dir", help="Existing unspool run directory")
    p_zoom.add_argument("--timestamps", type=_timestamps_arg, help="Comma-separated timestamps (e.g. 0:12,0:34.5,1:08)")
    p_zoom.add_argument("--shot", type=int, help="Single 1-based shot number from summary.json")
    p_zoom.add_argument("--shots", type=_shots_arg, help="Comma-separated 1-based shot numbers (e.g. 2,5,8)")
    p_zoom.add_argument("--range", type=_range_arg, help="Time range START-END (e.g. 0:04-0:07)")
    p_zoom.add_argument("--start", type=_time_arg, help="Range start time (SS, MM:SS, or HH:MM:SS)")
    p_zoom.add_argument("--end", type=_time_arg, help="Range end time (SS, MM:SS, or HH:MM:SS)")
    p_zoom.add_argument("--fps", type=float, default=None, help="Extract dense frames across the range/shot at this FPS")
    p_zoom.add_argument("--all-frames", action="store_true", help="Extract every decoded frame across the range/shot")
    p_zoom.add_argument("--width", type=int, default=0, help="Frame width in px; 0 keeps full native resolution (default: 0)")
    p_zoom.add_argument("--clip", choices=("webp", "gif", "mp4"), default=None, help="Export a looping motion clip")
    p_zoom.add_argument("--clip-fps", type=float, default=15.0, help="Framerate for animated WebP/GIF clips (default: 15)")
    p_zoom.add_argument("--clip-width", type=int, default=480, help="Width in px for motion clips; 0 = native (default: 480)")
    p_zoom.add_argument("--hero", action="store_true", help="Save directly into hero_frames/ or hero_clips/ (protected by unspool clean)")
    p_zoom.set_defaults(func=cmd_zoom)

    p_compare = sub.add_parser(
        "compare",
        help="Compare 2+ unspooled runs side by side into comparison.md + visual comparison_board.jpg",
    )
    p_compare.add_argument("targets", nargs="*", help="Two or more run directories to compare")
    p_compare.add_argument("--all", action="store_true", help="Compare all run directories inside --out-dir")
    p_compare.add_argument("--out-dir", default="./unspool-runs", help="Base runs directory for --all (default: ./unspool-runs)")
    p_compare.add_argument("--preset", choices=("tutorial", "reference"), default=None, help="Optionally filter to a single preset")
    p_compare.add_argument("--out", help="Output path for comparison Markdown (default: <parent>/comparison.md)")
    p_compare.add_argument("--board", help="Output path for visual comparison board JPEG (default: <parent>/comparison_board.jpg)")
    p_compare.add_argument("--no-board", action="store_true", help="Skip generating comparison_board.jpg")
    p_compare.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_compare.set_defaults(func=cmd_compare)

    p_list = sub.add_parser("list", help="List recently indexed unspool runs from the SQLite video library")
    p_list.add_argument("--preset", choices=("tutorial", "reference"), default=None, help="Filter by workflow preset")
    p_list.add_argument("--platform", default=None, help="Filter by platform (e.g. YouTube, Instagram, local)")
    p_list.add_argument("--has-notes", action="store_true", help="Only show runs with finished training.md or reference.md")
    p_list.add_argument("--limit", type=int, default=20, help="Max results to return (default: 20)")
    p_list.add_argument("--sync-dir", default=None, help="Optionally index/sync a runs directory before listing")
    p_list.add_argument("--db", default=None, help="Custom SQLite library DB path")
    p_list.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_list.set_defaults(func=cmd_list)

    p_search = sub.add_parser(
        "search",
        help="Full-text FTS5 + telemetry + perceptual HEX color search across your unspooled video archive",
    )
    p_search.add_argument("query", nargs="?", default=None, help="Full-text search query (title, transcript, OCR, chapters, comments, training.md, reference.md)")
    p_search.add_argument("--preset", choices=("tutorial", "reference"), default=None, help="Filter by workflow preset")
    p_search.add_argument("--platform", default=None, help="Filter by platform (e.g. YouTube, Instagram, local)")
    p_search.add_argument("--min-cpm", type=float, default=None, help="Minimum cuts per minute")
    p_search.add_argument("--max-cpm", type=float, default=None, help="Maximum cuts per minute")
    p_search.add_argument("--min-bpm", type=float, default=None, help="Minimum estimated music BPM")
    p_search.add_argument("--max-bpm", type=float, default=None, help="Maximum estimated music BPM")
    p_search.add_argument("--min-beat-sync", type=float, default=None, help="Minimum cut-to-beat alignment %% (0..100)")
    p_search.add_argument("--motion", choices=("static", "subtle", "pan", "high-motion"), default=None, help="Filter by dominant motion style")
    p_search.add_argument("--color", default=None, help="Find videos matching a target HEX swatch color (e.g. #C81D25)")
    p_search.add_argument("--has-notes", action="store_true", help="Only return runs with finished training.md or reference.md")
    p_search.add_argument("--limit", type=int, default=20, help="Max results to return (default: 20)")
    p_search.add_argument("--sync-dir", default=None, help="Optionally index/sync a runs directory before searching")
    p_search.add_argument("--db", default=None, help="Custom SQLite library DB path")
    p_search.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_search.set_defaults(func=cmd_search)

    p_index = sub.add_parser("index", help="Index or refresh run directories (and newly written training.md/reference.md) in the SQLite library")
    p_index.add_argument("targets", nargs="*", help="Specific run directories to index")
    p_index.add_argument("--all", action="store_true", help="Index all run directories inside --out-dir")
    p_index.add_argument("--out-dir", default="./unspool-runs", help="Base runs directory (default: ./unspool-runs)")
    p_index.add_argument("--prune", action="store_true", help="Remove library entries whose run directories no longer exist")
    p_index.add_argument("--db", default=None, help="Custom SQLite library DB path")
    p_index.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_index.set_defaults(func=cmd_index)

    p_clean = sub.add_parser(
        "clean",
        help="Remove raw media while protecting training.md, reference.md, hero_frames/, hero_clips/, and movie_barcode.jpg",
    )
    p_clean.add_argument("targets", nargs="*", help="One or more run directories to clean")
    p_clean.add_argument("--all", action="store_true", help="Clean every run directory inside --out-dir")
    p_clean.add_argument("--out-dir", default="./unspool-runs", help="Base runs directory for --all (default: ./unspool-runs)")
    p_clean.add_argument("--dry-run", action="store_true", help="Report what would be removed without deleting")
    p_clean.add_argument("--force", action="store_true", help="Allow cleaning directories lacking an unspool run marker")
    p_clean.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_clean.set_defaults(func=cmd_clean)

    p_doctor = sub.add_parser("doctor", help="Check yt-dlp, ffmpeg, ffprobe, JS runtimes (Deno), Python deps, and local ASR binaries")
    p_doctor.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_doctor.set_defaults(func=cmd_doctor)

    p_init = sub.add_parser(
        "init-agent",
        help="Install or manage the unspool Agent Skill across Antigravity, Claude Code, Codex, Cursor, Gemini CLI, Windsurf, OpenCode, and Copilot",
    )
    p_init.add_argument("--project", action="store_true", help="Install into ./.agents/skills/ in current project")
    p_init.add_argument("--target", help="Custom directory in which to write SKILL.md")
    p_init.add_argument("--all", action="store_true", help="Install into every supported agent directory, even if not yet created")
    p_init.add_argument("--list", action="store_true", help="List all supported agent skill locations and installation status")
    p_init.add_argument("--uninstall", action="store_true", help="Remove installed unspool SKILL.md files")
    p_init.add_argument("--mcp", action="store_true", help="Print MCP server setup instructions for Claude Code, Claude Desktop, Cursor, and Antigravity")
    p_init.add_argument("--mcp-json", action="store_true", help="Print raw mcpServers JSON snippet for `unspool mcp`")
    p_init.add_argument("--mcp-out-dir", default=None, help="Optional --out-dir to bake into the generated MCP config")
    p_init.set_defaults(func=cmd_init_agent)

    p_prompt = sub.add_parser("prompt", help="Print a copy-pasteable instruction block for any AI agent")
    p_prompt.set_defaults(func=cmd_prompt)

    p_update = sub.add_parser("update", help="Upgrade unspool from PyPI (or --repo) and refresh installed AI agent skills")
    p_update.add_argument("--check", action="store_true", help="Check if a newer release exists without installing")
    p_update.add_argument("--repo", help="Override with a GitHub repository URL")
    p_update.set_defaults(func=cmd_update)

    return parser


def main(argv: list[str] | None = None) -> None:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if raw_args and raw_args[0] not in SUBCOMMANDS and raw_args[0] not in ("-h", "--help", "-V", "--version"):
        raw_args = ["extract", *raw_args]

    parser = build_parser()
    args = parser.parse_args(raw_args)
    if not hasattr(args, "func"):
        parser.print_help()
        sys.exit(0)
    code = args.func(args)
    if args.command not in ("update", "mcp"):
        maybe_print_update_notice()
    sys.exit(code)
