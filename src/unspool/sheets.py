"""Upgraded Pillow contact sheets: aspect-aware grids, crisp typography pills, shot duration,
beat-sync accents, per-tile HEX color swatches, and synchronized bottom audio-waveform strip."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .media import format_time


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


def choose_sheet_grid(
    width: int | None,
    height: int | None,
    explicit_grid: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Auto-select a balanced contact-sheet grid based on video aspect ratio unless overridden."""
    if explicit_grid is not None:
        return explicit_grid
    if not width or not height or width <= 0 or height <= 0:
        return (4, 4)
    aspect = width / height
    if aspect < 0.8:
        # Vertical 9:16 Reels / Shorts: wide 5x2 grid avoids overly tall vertical strips
        return (5, 2)
    if aspect <= 1.2:
        # Square / 4:5
        return (4, 3)
    return (4, 4)


def _draw_pill(
    overlay_draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    *,
    bg: tuple[int, int, int, int] = (12, 14, 18, 208),
    fg: tuple[int, int, int, int] = (248, 250, 252, 255),
    dot_color: tuple[int, int, int, int] | None = None,
    pad_x: int = 7,
    pad_y: int = 4,
    align_right_x: int | None = None,
) -> tuple[int, int, int, int]:
    bbox = overlay_draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    dot_extra = 12 if dot_color else 0
    box_w = tw + 2 * pad_x + dot_extra
    box_h = th + 2 * pad_y

    x0 = (align_right_x - box_w) if align_right_x is not None else x
    y0 = y
    x1 = x0 + box_w
    y1 = y0 + box_h

    overlay_draw.rounded_rectangle([x0, y0, x1, y1], radius=5, fill=bg)
    text_x = x0 + pad_x
    if dot_color:
        cy = (y0 + y1) // 2
        cx = x0 + pad_x + 4
        overlay_draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=dot_color)
        text_x += dot_extra
    overlay_draw.text((text_x, y0 + pad_y - bbox[1]), text, fill=fg, font=font)
    return (x0, y0, x1, y1)


def _draw_swatch_tray(
    overlay_draw: ImageDraw.ImageDraw,
    x: int,
    bottom_y: int,
    palette: list[dict],
) -> None:
    swatches = [sw for sw in palette[:3] if isinstance(sw, dict) and sw.get("rgb")]
    if not swatches:
        return
    chip_w = 16
    chip_h = 11
    gap = 4
    pad = 4
    tray_w = len(swatches) * chip_w + (len(swatches) - 1) * gap + 2 * pad
    tray_h = chip_h + 2 * pad
    y0 = bottom_y - tray_h
    overlay_draw.rounded_rectangle(
        [x, y0, x + tray_w, bottom_y],
        radius=4,
        fill=(12, 14, 18, 200),
    )
    cx = x + pad
    cy = y0 + pad
    for sw in swatches:
        r, g, b = (int(v) for v in sw["rgb"][:3])
        overlay_draw.rounded_rectangle(
            [cx, cy, cx + chip_w, cy + chip_h],
            radius=2,
            fill=(r, g, b, 255),
            outline=(255, 255, 255, 90),
            width=1,
        )
        cx += chip_w + gap


def _draw_waveform_strip(
    canvas: Image.Image,
    *,
    x0: int,
    y0: int,
    strip_w: int,
    strip_h: int,
    chunk: list[dict],
    audio_analysis: dict,
    font_xs: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    curve = audio_analysis.get("energy_curve") or []
    if not curve or strip_w < 60:
        return

    origin = float(audio_analysis.get("energy_curve_origin") or 0.0)
    total_dur = float(audio_analysis.get("energy_curve_duration") or audio_analysis.get("duration_seconds") or 0.0)
    if total_dur <= 0:
        return

    sheet_start = float(chunk[0].get("shot_start_seconds", chunk[0]["seconds"]))
    last_end = chunk[-1].get("shot_end_seconds")
    sheet_end = float(last_end) if last_end is not None else float(chunk[-1]["seconds"])
    if sheet_end <= sheet_start:
        sheet_end = min(origin + total_dur, sheet_start + max(1.0, total_dur / 4.0))
    span = max(0.1, sheet_end - sheet_start)

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        [x0, y0, x0 + strip_w, y0 + strip_h],
        radius=6,
        fill=(22, 26, 35),
        outline=(46, 54, 68),
        width=1,
    )

    # Header line inside waveform strip
    left_label = (
        f"AUDIO TIMELINE  {format_time(sheet_start, include_ms=False)} - "
        f"{format_time(sheet_end, include_ms=False)}"
    )
    draw.text((x0 + 10, y0 + 6), left_label, fill=(168, 179, 198), font=font_xs)

    bpm = audio_analysis.get("estimated_bpm")
    align_pct = audio_analysis.get("beat_alignment_pct")
    avg_db = audio_analysis.get("avg_loudness_dbfs")
    right_parts: list[str] = []
    if bpm:
        right_parts.append(f"{bpm:.0f} BPM")
    if align_pct is not None:
        right_parts.append(f"{align_pct:.0f}% on-beat")
    elif avg_db is not None:
        right_parts.append(f"avg {avg_db:.1f} dBFS")
    if right_parts:
        right_text = " | ".join(right_parts)
        rb = draw.textbbox((0, 0), right_text, font=font_xs)
        draw.text((x0 + strip_w - (rb[2] - rb[0]) - 10, y0 + 6), right_text, fill=(134, 239, 172), font=font_xs)

    # Waveform bar region
    wave_x0 = x0 + 10
    wave_x1 = x0 + strip_w - 10
    wave_w = max(10, wave_x1 - wave_x0)
    wave_top = y0 + 24
    wave_bot = y0 + strip_h - 8
    wave_mid = (wave_top + wave_bot) // 2
    max_half_h = max(4, (wave_bot - wave_top) // 2 - 1)

    draw.line([(wave_x0, wave_mid), (wave_x1, wave_mid)], fill=(45, 55, 72), width=1)

    # Sample energy_curve across [sheet_start, sheet_end]
    n_curve = len(curve)
    bar_step = 4
    n_bars = max(1, wave_w // bar_step)
    for b_idx in range(n_bars):
        frac = (b_idx + 0.5) / n_bars
        t = sheet_start + frac * span
        rel = (t - origin) / total_dur
        c_idx = int(round(max(0.0, min(1.0, rel)) * (n_curve - 1)))
        amp = max(0.04, min(1.0, float(curve[c_idx])))
        half_h = max(1, int(round(amp * max_half_h)))
        bx = wave_x0 + b_idx * bar_step
        draw.rectangle(
            [bx, wave_mid - half_h, bx + max(1, bar_step - 2), wave_mid + half_h],
            fill=(96, 165, 250),
        )

    # Cut / frame tick markers across the waveform
    for fr in chunk:
        cut_t = float(fr.get("shot_start_seconds", fr["seconds"]))
        pos_frac = (cut_t - sheet_start) / span
        if 0.0 <= pos_frac <= 1.0:
            mx = int(round(wave_x0 + pos_frac * wave_w))
            tick_col = (16, 185, 129) if fr.get("on_beat") else (251, 191, 36)
            draw.line([(mx, wave_top), (mx, wave_bot)], fill=tick_col, width=2)


def build_contact_sheets(
    frames: list[dict],
    sheets_dir: Path,
    *,
    cols: int = 4,
    rows: int = 4,
    tile_width: int = 384,
    sheet_format: str = "jpg",
    stamp_badges: bool = True,
    audio_analysis: dict | None = None,
) -> list[dict]:
    """Compose upgraded Pillow contact sheets with aspect-aware layouts, crisp badges,
    per-shot color swatches, duration/motion/beat pills, and bottom audio-waveform strip."""
    if not frames:
        return []

    fmt_norm = sheet_format.lower()
    if fmt_norm not in ("jpg", "jpeg", "webp"):
        fmt_norm = "jpg"
    ext = "webp" if fmt_norm == "webp" else "jpg"

    sheets_dir.mkdir(parents=True, exist_ok=True)

    # Determine uniform tile height from first readable frame
    first_img_path = next((Path(f["path"]) for f in frames if Path(f["path"]).is_file()), None)
    if first_img_path is None:
        return []
    with Image.open(first_img_path) as sample_im:
        src_w, src_h = sample_im.size
    tile_w = max(120, tile_width)
    tile_h = max(80, int(round(tile_w * (src_h / max(1, src_w)))))

    margin = 12
    padding = 8
    per_sheet = cols * rows
    has_waveform = bool(audio_analysis and audio_analysis.get("energy_curve"))
    wave_h = 68 if has_waveform else 0
    wave_gap = 10 if has_waveform else 0

    font_size = 13 if tile_w >= 320 else 11
    font_badge = _load_font(font_size)
    font_meta = _load_font(max(10, font_size - 1))
    font_wave = _load_font(11)

    sheets: list[dict] = []
    sheet_num = 0
    for start_idx in range(0, len(frames), per_sheet):
        chunk = frames[start_idx : start_idx + per_sheet]
        if not chunk:
            continue
        sheet_num += 1
        actual_rows = min(rows, (len(chunk) + cols - 1) // cols)
        actual_cols = cols if len(chunk) >= cols else max(1, len(chunk))

        grid_w = actual_cols * tile_w + (actual_cols - 1) * padding
        grid_h = actual_rows * tile_h + (actual_rows - 1) * padding
        canvas_w = grid_w + 2 * margin
        canvas_h = grid_h + 2 * margin + wave_gap + wave_h

        canvas = Image.new("RGBA", (canvas_w, canvas_h), (15, 17, 21, 255))
        overlay = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        ov_draw = ImageDraw.Draw(overlay)

        for idx, fr in enumerate(chunk):
            r, c = divmod(idx, actual_cols)
            tx = margin + c * (tile_w + padding)
            ty = margin + r * (tile_h + padding)

            fp = Path(fr["path"])
            if fp.is_file():
                with Image.open(fp) as tile_im:
                    resized = tile_im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                canvas.paste(resized, (tx, ty))

            if not stamp_badges:
                continue

            # Top-left: #NNNN MM:SS
            label = f"#{fr['index']:04d} {format_time(fr['seconds'], include_ms=False)}"
            _draw_pill(ov_draw, tx + 6, ty + 6, label, font_badge)

            # Top-right: shot duration + motion/beat metadata (when available)
            dur = fr.get("shot_duration_seconds")
            motion = fr.get("motion_label")
            on_beat = fr.get("on_beat")
            meta_parts: list[str] = []
            if dur is not None:
                meta_parts.append(f"{dur:.1f}s")
            if motion and motion != "brief":
                meta_parts.append("fast" if motion == "high-motion" else str(motion))
            if on_beat:
                meta_parts.append("BEAT")
            if meta_parts:
                dot = (16, 185, 129, 255) if on_beat else None
                pill_bg = (16, 48, 38, 218) if on_beat else (12, 14, 18, 200)
                _draw_pill(
                    ov_draw,
                    0,
                    ty + 6,
                    " ".join(meta_parts),
                    font_meta,
                    bg=pill_bg,
                    dot_color=dot,
                    align_right_x=tx + tile_w - 6,
                )

            # Bottom-left: top 3 HEX color swatches for this shot
            palette = fr.get("palette") or []
            if palette:
                _draw_swatch_tray(ov_draw, tx + 6, ty + tile_h - 6, palette)

        composited = Image.alpha_composite(canvas, overlay).convert("RGB")

        if has_waveform and audio_analysis is not None:
            _draw_waveform_strip(
                composited,
                x0=margin,
                y0=margin + grid_h + wave_gap,
                strip_w=grid_w,
                strip_h=wave_h,
                chunk=chunk,
                audio_analysis=audio_analysis,
                font_xs=font_wave,
            )

        sheet_path = sheets_dir / f"sheet_{sheet_num:03d}.{ext}"
        if ext == "webp":
            composited.save(sheet_path, format="WEBP", quality=85, method=4)
        else:
            composited.save(sheet_path, format="JPEG", quality=88)

        sheets.append({
            "index": sheet_num,
            "path": str(sheet_path),
            "rel_path": f"{sheets_dir.name}/{sheet_path.name}",
            "start_frame": chunk[0]["index"],
            "end_frame": chunk[-1]["index"],
            "start_timestamp": chunk[0]["timestamp"],
            "end_timestamp": chunk[-1]["timestamp"],
            "layout": f"{actual_cols}x{actual_rows}",
            "format": ext,
            "stamped": stamp_badges,
            "has_waveform": has_waveform,
        })

    return sheets
