"""Command-line interface for unspool."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import UnspoolError, check_dependencies, expand_playlist, is_url, parse_time, run_batch, run_extract
from .skill_template import AGENT_PROMPT, SKILL_MD

SUBCOMMANDS = {"extract", "doctor", "init-agent", "prompt"}


def _time_arg(value: str) -> float:
    try:
        return parse_time(value)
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
        help="Workflow preset: 'tutorial' (default) or 'reference' (defaults to --mode scene --contact-sheet + pacing stats for non-tutorial inspiration videos)",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "fps", "scene", "keyframes"),
        default=None,
        help="Frame mode: 'all' (every frame), 'fps' (fixed rate), 'scene' (visual cuts + pacing stats), or 'keyframes' (ultra-fast I-frames)",
    )
    parser.add_argument("--fps", type=float, default=1.0, help="Frames/sec for --mode fps (default: 1.0)")
    parser.add_argument(
        "--scene-threshold",
        type=float,
        default=0.25,
        help="Scene threshold 0..1 for --mode scene (default: 0.25)",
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
        help="Also generate tiled contact sheet JPEGs for fast AI visual skimming",
    )
    parser.add_argument(
        "--sheet-grid",
        type=_grid_arg,
        default=(4, 4),
        help="Contact sheet grid COLSxROWS (default: 4x4)",
    )
    parser.add_argument("--no-frames", action="store_true", help="Skip frame extraction")
    parser.add_argument(
        "--audio",
        action="store_true",
        help="Always extract 16kHz mono audio.mp3 (auto-extracted when no captions exist)",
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
    return 0 if report["ok"] else 2


def cmd_init_agent(args: argparse.Namespace) -> int:
    targets: list[Path] = []
    if args.target:
        targets.append(Path(args.target).expanduser().resolve() / "SKILL.md")
    elif args.project:
        targets.append(Path.cwd() / ".agents" / "skills" / "unspool" / "SKILL.md")
    else:
        home = Path.home()
        targets.append(home / ".agents" / "skills" / "unspool" / "SKILL.md")
        if (home / ".claude").is_dir():
            targets.append(home / ".claude" / "skills" / "unspool" / "SKILL.md")

    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(SKILL_MD, encoding="utf-8")
        print(f"Installed agent skill -> {target}")
    return 0


def cmd_prompt(_args: argparse.Namespace) -> int:
    print(AGENT_PROMPT.strip())
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    sources = _load_sources(args)
    resolved_mode = args.mode if args.mode is not None else ("scene" if args.preset == "reference" else "fps")
    resolved_contact_sheet = args.contact_sheet or (args.preset == "reference")
    common_kwargs = dict(
        out_dir=args.out_dir,
        preset=args.preset,
        mode=resolved_mode,
        fps=args.fps,
        scene_threshold=args.scene_threshold,
        max_frames=args.max_frames,
        width=args.width,
        max_height=args.max_height,
        video_only=args.video_only,
        concurrent_fragments=args.concurrent_fragments,
        start=args.start,
        end=args.end,
        save_clip=args.save_clip,
        contact_sheet=resolved_contact_sheet,
        sheet_grid=args.sheet_grid,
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

    batch_result = run_batch(sources=sources, jobs=args.jobs, **common_kwargs)
    print(json.dumps(batch_result, indent=2))
    return 0 if batch_result["error_count"] == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="unspool",
        description=(
            "Unspool YouTube, Instagram, and local videos in parallel via yt-dlp + ffmpeg into "
            "frame-by-frame visuals, contact sheets, captions, audio, and clean training Markdown."
        ),
        epilog=(
            "Shorthand: `unspool <URL1> [URL2 ...] [extract options]` runs `extract` directly.\n"
            "Examples:\n"
            "  unspool doctor\n"
            "  unspool init-agent\n"
            "  unspool \"https://www.instagram.com/reel/...\" --mode all\n"
            "  unspool \"https://www.instagram.com/reel/...\" --preset reference\n"
            "  unspool \"<url1>\" \"<url2>\" \"<url3>\" --jobs 3 --mode keyframes --contact-sheet\n"
            "  unspool --from-file links.txt --jobs 4 --mode scene"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command")

    p_extract = sub.add_parser("extract", help="Download one or more videos and extract frames/audio/Markdown")
    add_extract_args(p_extract)
    p_extract.set_defaults(func=cmd_extract)

    p_doctor = sub.add_parser("doctor", help="Check that yt-dlp, ffmpeg, and ffprobe are installed")
    p_doctor.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    p_doctor.set_defaults(func=cmd_doctor)

    p_init = sub.add_parser(
        "init-agent",
        help="Install the unspool Agent Skill into ~/.agents/skills/ (and ~/.claude/skills/)",
    )
    p_init.add_argument("--project", action="store_true", help="Install into ./.agents/skills/ in current project")
    p_init.add_argument("--target", help="Custom directory in which to write SKILL.md")
    p_init.set_defaults(func=cmd_init_agent)

    p_prompt = sub.add_parser("prompt", help="Print a copy-pasteable instruction block for any AI agent")
    p_prompt.set_defaults(func=cmd_prompt)

    return parser


def main(argv: list[str] | None = None) -> None:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    # Route shorthand invocations (`unspool <url> ...` or `unspool --from-file ...`) to `extract`
    if raw_args and raw_args[0] not in SUBCOMMANDS and raw_args[0] not in ("-h", "--help", "-V", "--version"):
        raw_args = ["extract", *raw_args]

    parser = build_parser()
    args = parser.parse_args(raw_args)
    if not hasattr(args, "func"):
        parser.print_help()
        sys.exit(0)
    sys.exit(args.func(args))
