"""Command-line interface for unspool."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import check_dependencies, parse_time, run_extract
from .skill_template import AGENT_PROMPT, SKILL_MD

SUBCOMMANDS = {"extract", "doctor", "init-agent", "prompt"}


def _time_arg(value: str) -> float:
    try:
        return parse_time(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def add_extract_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("source", help="YouTube/Instagram URL or local video path")
    parser.add_argument(
        "--out-dir",
        default="./unspool-runs",
        help="Parent directory for output runs (default: ./unspool-runs)",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "fps", "scene"),
        default="fps",
        help="Frame mode: 'all' (every frame), 'fps' (fixed rate, default), or 'scene' (visual cuts)",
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
    parser.add_argument("--start", type=_time_arg, help="Start time (SS, MM:SS, or HH:MM:SS)")
    parser.add_argument("--end", type=_time_arg, help="End time (SS, MM:SS, or HH:MM:SS)")
    parser.add_argument("--save-clip", action="store_true", help="Also save a trimmed clip.mp4 when --start/--end are set")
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
    result = run_extract(
        source=args.source,
        out_dir=args.out_dir,
        mode=args.mode,
        fps=args.fps,
        scene_threshold=args.scene_threshold,
        max_frames=args.max_frames,
        width=args.width,
        start=args.start,
        end=args.end,
        save_clip=args.save_clip,
        no_frames=args.no_frames,
        audio=args.audio,
        sub_langs=args.sub_langs,
        cookies=args.cookies,
        cookies_from_browser=args.cookies_from_browser,
    )
    print(json.dumps(result, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="unspool",
        description=(
            "Unspool YouTube, Instagram, and local videos via yt-dlp + ffmpeg into "
            "frame-by-frame visuals, captions, audio, and clean training Markdown."
        ),
        epilog=(
            "Shorthand: `unspool <URL> [extract options]` runs `extract` directly.\n"
            "Examples:\n"
            "  unspool doctor\n"
            "  unspool init-agent\n"
            "  unspool \"https://www.instagram.com/reel/...\" --mode all\n"
            "  unspool \"https://www.youtube.com/watch?v=...\" --mode fps --fps 1"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command")

    p_extract = sub.add_parser("extract", help="Download a video and extract frames/audio/Markdown")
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
    if raw_args and not raw_args[0].startswith("-") and raw_args[0] not in SUBCOMMANDS:
        raw_args = ["extract", *raw_args]

    parser = build_parser()
    args = parser.parse_args(raw_args)
    if not hasattr(args, "func"):
        parser.print_help()
        sys.exit(0)
    sys.exit(args.func(args))
