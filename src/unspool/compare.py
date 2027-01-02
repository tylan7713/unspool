"""Multi-video cross-synthesis & reference comparison (`unspool compare` + MCP `compare_runs`)."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .markdown import sanitize_untrusted_text
from .media import UnspoolError, format_time, resolve_display_title, yaml_escape


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:  # noqa: S112
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _aspect_label(width: int | None, height: int | None) -> str:
    if not width or not height or width <= 0 or height <= 0:
        return "unknown"
    ratio = width / height
    if abs(ratio - 9 / 16) < 0.08:
        return "9:16"
    if abs(ratio - 16 / 9) < 0.08:
        return "16:9"
    if abs(ratio - 1.0) < 0.08:
        return "1:1"
    if abs(ratio - 4 / 5) < 0.06:
        return "4:5"
    if abs(ratio - 4 / 3) < 0.08:
        return "4:3"
    return f"{width}x{height}"


def _num_stats(values: list[float | int | None]) -> dict | None:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    return {
        "count": len(clean),
        "min": round(min(clean), 2),
        "median": round(statistics.median(clean), 2),
        "mean": round(sum(clean) / len(clean), 2),
        "max": round(max(clean), 2),
    }


def _rgb_dist(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _cluster_shared_colors(entries: list[dict], threshold: float = 48.0) -> list[dict]:
    """Cluster dominant HEX colors across all compared videos to find recurring shared palette tones."""
    clusters: list[dict] = []
    for entry in entries:
        run_name = entry["run_name"]
        for sw in (entry.get("palette") or [])[:5]:
            rgb = sw.get("rgb")
            if not rgb or len(rgb) < 3:
                continue
            matched = None
            for cl in clusters:
                if _rgb_dist(rgb, cl["rgb"]) <= threshold:
                    matched = cl
                    break
            if matched is None:
                clusters.append({
                    "hex": sw["hex"],
                    "rgb": [int(rgb[0]), int(rgb[1]), int(rgb[2])],
                    "videos": {run_name},
                    "total_pct": float(sw.get("pct") or 0.0),
                })
            else:
                matched["videos"].add(run_name)
                matched["total_pct"] += float(sw.get("pct") or 0.0)

    total_videos = max(1, len(entries))
    out = [
        {
            "hex": cl["hex"],
            "rgb": cl["rgb"],
            "video_count": len(cl["videos"]),
            "share_pct": round((len(cl["videos"]) / total_videos) * 100.0, 1),
            "avg_coverage_pct": round(cl["total_pct"] / max(1, len(cl["videos"])), 1),
        }
        for cl in clusters
    ]
    out.sort(key=lambda item: (item["video_count"], item["avg_coverage_pct"]), reverse=True)
    return out[:10]


def _extract_run_metrics(run_dir: Path) -> dict:
    resolved = run_dir.expanduser().resolve()
    summary_path = resolved / "summary.json"
    if not summary_path.is_file():
        raise UnspoolError(f"summary.json not found in {resolved} (cannot compare cleaned or non-unspool directories).")
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UnspoolError(f"Failed to read {summary_path}: {exc}") from exc

    meta = summary.get("metadata") or {}
    pacing = summary.get("pacing") or {}
    shots = pacing.get("shots") or []
    telemetry = summary.get("telemetry") or {}
    color = telemetry.get("color") or {}
    audio = telemetry.get("audio") or {}

    hook_shot_s = float(shots[0]["duration_seconds"]) if shots else None
    shots_first_3s = sum(1 for sh in shots if float(sh.get("start_seconds", 999.0)) < 3.0) if shots else None

    motion_breakdown = pacing.get("motion_breakdown") or {}
    total_motion = sum(int(v) for v in motion_breakdown.values())
    dynamic_count = int(motion_breakdown.get("pan", 0)) + int(motion_breakdown.get("high-motion", 0))
    dynamic_motion_pct = round((dynamic_count / total_motion) * 100.0, 1) if total_motion > 0 else None
    dominant_motion = (
        max(motion_breakdown.items(), key=lambda kv: kv[1])[0] if motion_breakdown else None
    )

    # Locate hook thumbnail & movie barcode for the visual comparison board
    hook_frame: Path | None = None
    for candidate_dir in (resolved / "frames", resolved / "hero_frames"):
        if candidate_dir.is_dir():
            imgs = sorted(p for p in candidate_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
            if imgs:
                hook_frame = imgs[0]
                break

    barcode_path = resolved / "movie_barcode.jpg"
    sheets = summary.get("contact_sheets") or []
    first_sheet = Path(sheets[0]["path"]) if sheets and Path(sheets[0].get("path", "")).is_file() else None

    return {
        "run_dir": str(resolved),
        "run_name": resolved.name,
        "title": sanitize_untrusted_text(resolve_display_title(meta, resolved.name), single_line=True),
        "preset": summary.get("preset") or "tutorial",
        "platform": sanitize_untrusted_text(meta.get("platform") or "local", single_line=True),
        "creator": sanitize_untrusted_text(meta.get("uploader") or "", single_line=True) or None,
        "url": sanitize_untrusted_text(meta.get("url") or summary.get("source") or "", single_line=True),
        "duration_seconds": round(float(meta.get("duration") or 0.0), 2),
        "width": meta.get("width"),
        "height": meta.get("height"),
        "aspect": _aspect_label(meta.get("width"), meta.get("height")),
        "shot_count": pacing.get("shot_count") or summary.get("frame_count"),
        "hook_shot_seconds": round(hook_shot_s, 2) if hook_shot_s is not None else None,
        "shots_in_first_3s": shots_first_3s,
        "avg_shot_seconds": pacing.get("avg_shot_seconds"),
        "median_shot_seconds": pacing.get("median_shot_seconds"),
        "min_shot_seconds": pacing.get("min_shot_seconds"),
        "max_shot_seconds": pacing.get("max_shot_seconds"),
        "cuts_per_minute": pacing.get("cuts_per_minute"),
        "motion_breakdown": motion_breakdown,
        "dominant_motion": dominant_motion,
        "dynamic_motion_pct": dynamic_motion_pct,
        "estimated_bpm": audio.get("estimated_bpm"),
        "bpm_confidence": audio.get("bpm_confidence"),
        "beat_alignment_pct": audio.get("beat_alignment_pct"),
        "avg_loudness_dbfs": audio.get("avg_loudness_dbfs"),
        "silence_ratio": audio.get("silence_ratio"),
        "palette": (color.get("palette") or [])[:5],
        "grade": color.get("grade") or {},
        "hook_frame_path": str(hook_frame) if hook_frame else None,
        "movie_barcode_path": str(barcode_path) if barcode_path.is_file() else None,
        "contact_sheet_path": str(first_sheet) if first_sheet else None,
        "markdown_path": str(resolved / "video.md") if (resolved / "video.md").is_file() else None,
    }


def _compute_benchmarks(entries: list[dict]) -> dict:
    benchmarks = {
        "duration_seconds": _num_stats([e["duration_seconds"] for e in entries]),
        "hook_shot_seconds": _num_stats([e["hook_shot_seconds"] for e in entries]),
        "shots_in_first_3s": _num_stats([e["shots_in_first_3s"] for e in entries]),
        "avg_shot_seconds": _num_stats([e["avg_shot_seconds"] for e in entries]),
        "median_shot_seconds": _num_stats([e["median_shot_seconds"] for e in entries]),
        "cuts_per_minute": _num_stats([e["cuts_per_minute"] for e in entries]),
        "estimated_bpm": _num_stats([e["estimated_bpm"] for e in entries]),
        "beat_alignment_pct": _num_stats([e["beat_alignment_pct"] for e in entries]),
        "dynamic_motion_pct": _num_stats([e["dynamic_motion_pct"] for e in entries]),
    }

    leaders: dict[str, dict | None] = {
        "fastest_hook": None,
        "fastest_pacing": None,
        "tightest_beat_sync": None,
    }
    with_hook = [e for e in entries if e["hook_shot_seconds"] is not None]
    if with_hook:
        best = min(with_hook, key=lambda e: float(e["hook_shot_seconds"]))
        leaders["fastest_hook"] = {"title": best["title"], "run_name": best["run_name"], "value": best["hook_shot_seconds"]}

    with_cpm = [e for e in entries if e["cuts_per_minute"] is not None and float(e["cuts_per_minute"]) > 0]
    if with_cpm:
        best = max(with_cpm, key=lambda e: float(e["cuts_per_minute"]))
        leaders["fastest_pacing"] = {"title": best["title"], "run_name": best["run_name"], "value": best["cuts_per_minute"]}

    with_beat = [e for e in entries if e["beat_alignment_pct"] is not None and float(e["beat_alignment_pct"]) > 0]
    if with_beat:
        best = max(with_beat, key=lambda e: float(e["beat_alignment_pct"]))
        leaders["tightest_beat_sync"] = {"title": best["title"], "run_name": best["run_name"], "value": best["beat_alignment_pct"]}

    def _majority(key_fn) -> dict | None:
        vals = [v for e in entries if (v := key_fn(e))]
        if not vals:
            return None
        label, count = Counter(vals).most_common(1)[0]
        return {"label": label, "count": count, "total": len(vals)}

    consensus = {
        "contrast": _majority(lambda e: (e.get("grade") or {}).get("contrast_label")),
        "saturation": _majority(lambda e: (e.get("grade") or {}).get("saturation_label")),
        "warmth": _majority(lambda e: (e.get("grade") or {}).get("warmth_label")),
        "motion": _majority(lambda e: e.get("dominant_motion")),
    }

    shared_colors = _cluster_shared_colors(entries)
    return {
        "stats": benchmarks,
        "leaders": leaders,
        "consensus": consensus,
        "shared_colors": shared_colors,
    }


def render_comparison_board(
    entries: list[dict],
    analysis: dict,
    out_path: Path,
) -> Path | None:
    """Render a high-signal side-by-side visual `comparison_board.jpg` comparing hooks,
    color arcs (movie barcodes), HEX palettes, pacing, BPM, and beat-sync across runs."""
    if not entries:
        return None

    width = 1280
    pad = 18
    header_h = 68
    row_h = 132
    row_gap = 12
    canvas_h = header_h + pad + len(entries) * (row_h + row_gap) + pad

    canvas = Image.new("RGB", (width, canvas_h), (13, 15, 20))
    draw = ImageDraw.Draw(canvas)

    font_title = _load_font(17)
    font_sub = _load_font(13)
    font_sm = _load_font(12)
    font_xs = _load_font(11)

    # Header bar
    draw.rectangle([0, 0, width, header_h], fill=(20, 24, 33))
    draw.line([(0, header_h), (width, header_h)], fill=(45, 53, 68), width=1)
    draw.text((pad, 14), f"UNSPOOL COMPARISON BOARD  ({len(entries)} VIDEOS)", fill=(241, 245, 249), font=font_title)

    stats = analysis.get("stats") or {}
    summary_parts: list[str] = []
    if stats.get("hook_shot_seconds"):
        summary_parts.append(f"Median Hook: {stats['hook_shot_seconds']['median']}s")
    if stats.get("cuts_per_minute"):
        summary_parts.append(f"Median Tempo: {stats['cuts_per_minute']['median']} cpm")
    if stats.get("estimated_bpm"):
        summary_parts.append(f"Median BPM: {stats['estimated_bpm']['median']:.0f}")
    if stats.get("beat_alignment_pct"):
        summary_parts.append(f"Avg Beat-Sync: {stats['beat_alignment_pct']['mean']:.0f}%")
    if summary_parts:
        draw.text((pad, 40), "  |  ".join(summary_parts), fill=(134, 239, 172), font=font_sm)

    # Render one card row per video
    y = header_h + pad
    thumb_w = 164
    thumb_h = 100
    swatch_col_w = 140
    bar_w = width - 2 * pad - thumb_w - swatch_col_w - 48

    for idx, entry in enumerate(entries, start=1):
        card_x0 = pad
        card_x1 = width - pad
        draw.rounded_rectangle(
            [card_x0, y, card_x1, y + row_h],
            radius=8,
            fill=(20, 24, 32),
            outline=(42, 49, 64),
            width=1,
        )

        # Left: opening hook thumbnail
        tx = card_x0 + 14
        ty = y + (row_h - thumb_h) // 2
        hook_path = Path(entry["hook_frame_path"]) if entry.get("hook_frame_path") else None
        if hook_path and hook_path.is_file():
            try:
                with Image.open(hook_path) as im:
                    thumb = ImageOps.fit(im.convert("RGB"), (thumb_w, thumb_h), method=Image.Resampling.LANCZOS)
                canvas.paste(thumb, (tx, ty))
            except OSError:
                draw.rectangle([tx, ty, tx + thumb_w, ty + thumb_h], fill=(32, 37, 48))
        else:
            draw.rectangle([tx, ty, tx + thumb_w, ty + thumb_h], fill=(32, 37, 48))
        draw.rectangle([tx, ty, tx + thumb_w, ty + thumb_h], outline=(62, 70, 88), width=1)

        # Middle column: title + metrics + color barcode strip
        mx = tx + thumb_w + 16
        title_str = f"#{idx}  {entry['title']}"
        if len(title_str) > 58:
            title_str = title_str[:55] + "..."
        draw.text((mx, y + 12), title_str, fill=(248, 250, 252), font=font_sub)

        meta_bits = [
            entry["aspect"],
            format_time(entry["duration_seconds"], include_ms=False),
        ]
        if entry.get("hook_shot_seconds") is not None:
            meta_bits.append(f"hook {entry['hook_shot_seconds']}s")
        if entry.get("cuts_per_minute") is not None:
            meta_bits.append(f"{entry['cuts_per_minute']} cpm")
        if entry.get("estimated_bpm") is not None:
            meta_bits.append(f"{entry['estimated_bpm']:.0f} BPM")
        if entry.get("beat_alignment_pct") is not None:
            meta_bits.append(f"{entry['beat_alignment_pct']:.0f}% beat")
        if entry.get("dominant_motion"):
            meta_bits.append(str(entry["dominant_motion"]))

        draw.text((mx, y + 34), " · ".join(meta_bits), fill=(148, 163, 184), font=font_xs)

        # Barcode strip (crop actual barcode region from movie_barcode.jpg, or draw proportional swatches)
        bar_y = y + 60
        bar_h = 52
        bc_path = Path(entry["movie_barcode_path"]) if entry.get("movie_barcode_path") else None
        drawn_bc = False
        if bc_path and bc_path.is_file():
            try:
                with Image.open(bc_path) as bc_im:
                    # Crop inside the barcode padding (16px padding, top 140px bar)
                    crop_box = (16, 16, max(32, bc_im.width - 16), min(bc_im.height, 156))
                    strip = bc_im.crop(crop_box).convert("RGB").resize((bar_w, bar_h), Image.Resampling.BILINEAR)
                canvas.paste(strip, (mx, bar_y))
                drawn_bc = True
            except OSError:
                drawn_bc = False

        if not drawn_bc:
            pal = entry.get("palette") or []
            if pal:
                total_p = sum(max(1.0, float(sw.get("pct") or 1.0)) for sw in pal)
                cur_x = mx
                for sw in pal:
                    seg_w = max(8, int(round(bar_w * (max(1.0, float(sw.get("pct") or 1.0)) / total_p))))
                    rgb = tuple(int(v) for v in sw["rgb"][:3])
                    draw.rectangle([cur_x, bar_y, min(mx + bar_w, cur_x + seg_w), bar_y + bar_h], fill=rgb)
                    cur_x += seg_w
            else:
                draw.rectangle([mx, bar_y, mx + bar_w, bar_y + bar_h], fill=(32, 37, 48))
        draw.rectangle([mx, bar_y, mx + bar_w, bar_y + bar_h], outline=(58, 66, 82), width=1)

        # Far-right column: stacked HEX swatches
        sx = mx + bar_w + 16
        sy = y + 18
        for sw in (entry.get("palette") or [])[:4]:
            rgb = tuple(int(v) for v in sw["rgb"][:3])
            draw.rounded_rectangle([sx, sy, sx + 18, sy + 18], radius=3, fill=rgb, outline=(90, 98, 115))
            draw.text((sx + 24, sy + 2), f"{sw['hex']} {float(sw.get('pct') or 0):.0f}%", fill=(226, 232, 240), font=font_xs)
            sy += 24

        y += row_h + row_gap

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=90)
    return out_path


def write_comparison_markdown(
    entries: list[dict],
    analysis: dict,
    out_path: Path,
    board_path: Path | None = None,
) -> Path:
    stats = analysis["stats"]
    leaders = analysis["leaders"]
    consensus = analysis["consensus"]
    shared = analysis["shared_colors"]

    recurring_hex = [c["hex"] for c in shared if c["video_count"] >= 2][:6]

    lines = [
        "---",
        'kind: "comparison"',
        f"video_count: {len(entries)}",
    ]
    if stats.get("hook_shot_seconds"):
        lines.append(f"median_hook_seconds: {stats['hook_shot_seconds']['median']}")
    if stats.get("cuts_per_minute"):
        lines.append(f"median_cuts_per_minute: {stats['cuts_per_minute']['median']}")
    if stats.get("estimated_bpm"):
        lines.append(f"median_bpm: {stats['estimated_bpm']['median']}")
    if stats.get("beat_alignment_pct"):
        lines.append(f"avg_beat_alignment_pct: {stats['beat_alignment_pct']['mean']}")
    if recurring_hex:
        lines.append(f"shared_colors: [{', '.join(yaml_escape(h) for h in recurring_hex)}]")
    lines.extend([
        "---",
        "",
        f"# Cross-Video Comparison ({len(entries)} Videos)",
        "",
    ])

    if board_path is not None and board_path.is_file():
        try:
            rel_board = str(board_path.relative_to(out_path.parent))
        except ValueError:
            rel_board = str(board_path)
        lines.extend([f"![Comparison Board]({rel_board})", ""])

    lines.extend([
        "## Side-by-Side Metrics Matrix",
        "",
        "| # | Video | Aspect | Dur | Hook | Shots (<3s) | Avg Shot | Cuts/Min | BPM | Beat-Sync | Motion | Top Colors |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for idx, e in enumerate(entries, start=1):
        title_cell = e["title"].replace("|", "\\|")
        hook_str = f"{e['hook_shot_seconds']}s" if e["hook_shot_seconds"] is not None else "—"
        s3_str = str(e["shots_in_first_3s"]) if e["shots_in_first_3s"] is not None else "—"
        avg_s = f"{e['avg_shot_seconds']}s" if e["avg_shot_seconds"] is not None else "—"
        cpm_s = f"{e['cuts_per_minute']}" if e["cuts_per_minute"] is not None else "—"
        bpm_s = f"{e['estimated_bpm']:.0f}" if e["estimated_bpm"] is not None else "—"
        beat_s = f"{e['beat_alignment_pct']:.0f}%" if e["beat_alignment_pct"] is not None else "—"
        mot_s = e["dominant_motion"] or "—"
        cols_s = " ".join(f"`{sw['hex']}`" for sw in (e.get("palette") or [])[:3]) or "—"
        lines.append(
            f"| {idx} | {title_cell} | {e['aspect']} | {format_time(e['duration_seconds'], False)} "
            f"| {hook_str} | {s3_str} | {avg_s} | {cpm_s} | {bpm_s} | {beat_s} | {mot_s} | {cols_s} |"
        )

    lines.extend(["", "## Batch Benchmarks & Consensus Patterns", ""])
    if stats.get("hook_shot_seconds"):
        st = stats["hook_shot_seconds"]
        lines.append(f"- **Opening hook duration:** median `{st['median']}s` (mean `{st['mean']}s`, range `{st['min']}s`–`{st['max']}s`)")
    if stats.get("cuts_per_minute"):
        st = stats["cuts_per_minute"]
        lines.append(f"- **Edit tempo:** median `{st['median']} cuts/min` (mean `{st['mean']}`, range `{st['min']}`–`{st['max']}`)")
    if stats.get("avg_shot_seconds"):
        st = stats["avg_shot_seconds"]
        lines.append(f"- **Average shot length:** median `{st['median']}s` (range `{st['min']}s`–`{st['max']}s`)")
    if stats.get("estimated_bpm"):
        st = stats["estimated_bpm"]
        lines.append(f"- **Music tempo (BPM):** median `{st['median']} BPM` (range `{st['min']}`–`{st['max']}` across {st['count']} rhythmic video(s))")
    if stats.get("beat_alignment_pct"):
        st = stats["beat_alignment_pct"]
        lines.append(f"- **Cut-to-beat alignment:** avg `{st['mean']}%` (median `{st['median']}%`, best `{st['max']}%`)")
    if stats.get("dynamic_motion_pct"):
        st = stats["dynamic_motion_pct"]
        lines.append(f"- **Dynamic motion share (`pan` + `high-motion`):** avg `{st['mean']}%` of shots")

    consensus_parts = []
    for k, label_name in (("contrast", "contrast"), ("saturation", "saturation"), ("warmth", "warmth"), ("motion", "dominant motion")):
        c = consensus.get(k)
        if c:
            consensus_parts.append(f"{c['label']} {label_name} ({c['count']}/{c['total']})")
    if consensus_parts:
        lines.append(f"- **Visual consensus:** {', '.join(consensus_parts)}")

    if leaders.get("fastest_hook"):
        ld = leaders["fastest_hook"]
        lines.append(f"- **Fastest hook:** `{ld['title']}` ({ld['value']}s)")
    if leaders.get("fastest_pacing"):
        ld = leaders["fastest_pacing"]
        lines.append(f"- **Fastest edit tempo:** `{ld['title']}` ({ld['value']} cuts/min)")
    if leaders.get("tightest_beat_sync"):
        ld = leaders["tightest_beat_sync"]
        lines.append(f"- **Tightest beat-sync:** `{ld['title']}` ({ld['value']}%)")

    if shared:
        lines.extend(["", "## Shared & Signature Color Palettes", ""])
        lines.append("| Color | Appears In | Avg Coverage |")
        lines.append("|---|---:|---:|")
        for c in shared[:8]:
            lines.append(f"| `{c['hex']}` | {c['video_count']}/{len(entries)} ({c['share_pct']:.0f}%) | {c['avg_coverage_pct']:.1f}% |")

    lines.extend(["", "## Per-Video Run Index", ""])
    for idx, e in enumerate(entries, start=1):
        lines.append(f"{idx}. **{e['title']}** — `{e['run_dir']}` ({e['preset']}, {e['platform']})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out_path


def compare_runs(
    run_dirs: list[Path],
    *,
    out_markdown: Path | None = None,
    board_path: Path | None = None,
    render_board: bool = True,
    preset_filter: str | None = None,
) -> dict:
    """Compare 2+ unspooled run directories and generate `comparison.md` + `comparison_board.jpg`."""
    entries: list[dict] = []
    skipped: list[dict] = []
    for d in run_dirs:
        try:
            entry = _extract_run_metrics(Path(d))
        except UnspoolError as exc:
            skipped.append({"run_dir": str(d), "reason": str(exc)})
            continue
        if preset_filter and entry["preset"] != preset_filter:
            continue
        entries.append(entry)

    if len(entries) < 2:
        raise UnspoolError(
            f"Need at least 2 comparable run directories with summary.json (found {len(entries)})."
        )

    analysis = _compute_benchmarks(entries)
    base_dir = out_markdown.parent if out_markdown else Path(entries[0]["run_dir"]).parent
    md_path = out_markdown.expanduser().resolve() if out_markdown else (base_dir / "comparison.md").resolve()
    img_path: Path | None = None
    if render_board:
        target_board = board_path.expanduser().resolve() if board_path else (md_path.parent / "comparison_board.jpg").resolve()
        img_path = render_comparison_board(entries, analysis, target_board)

    write_comparison_markdown(entries, analysis, md_path, board_path=img_path)

    return {
        "ok": True,
        "video_count": len(entries),
        "skipped_count": len(skipped),
        "markdown_path": str(md_path),
        "board_path": str(img_path) if img_path else None,
        "benchmarks": analysis["stats"],
        "leaders": analysis["leaders"],
        "consensus": analysis["consensus"],
        "shared_colors": analysis["shared_colors"],
        "videos": [
            {
                k: v
                for k, v in e.items()
                if k not in ("hook_frame_path", "movie_barcode_path", "contact_sheet_path", "markdown_path")
            }
            for e in entries
        ],
    }
