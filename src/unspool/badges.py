"""Pure-stdlib crisp pixel-font timestamp badge stamper for contact sheet tiles.

Works on every ffmpeg build (including Homebrew ffmpeg without libfreetype/drawtext)
with zero third-party Python dependencies.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

# 5x7 bitmap glyphs (each row is 5 bits, MSB on the left)
GLYPHS: dict[str, tuple[int, ...]] = {
    "0": (0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110),
    "1": (0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "2": (0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111),
    "3": (0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110),
    "4": (0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010),
    "5": (0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110),
    "6": (0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110),
    "7": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000),
    "8": (0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110),
    "9": (0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100),
    ":": (0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000),
    ".": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100),
    "#": (0b01010, 0b01010, 0b11111, 0b01010, 0b11111, 0b01010, 0b01010),
    "-": (0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000),
    " ": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000),
}


def _draw_badge(buf: bytearray, img_w: int, img_h: int, x0: int, y0: int, text: str, scale: int = 2) -> None:
    char_w = 6 * scale
    glyph_h = 7 * scale
    pad_x = 4 * scale
    pad_y = 3 * scale
    box_w = len(text) * char_w - scale + 2 * pad_x
    box_h = glyph_h + 2 * pad_y

    bx1 = max(0, x0)
    by1 = max(0, y0)
    bx2 = min(img_w, x0 + box_w)
    by2 = min(img_h, y0 + box_h)

    # Dark semi-transparent pill background (~75% opacity black)
    for y in range(by1, by2):
        row_off = y * img_w * 3
        for x in range(bx1, bx2):
            idx = row_off + x * 3
            buf[idx] >>= 2
            buf[idx + 1] >>= 2
            buf[idx + 2] >>= 2

    # Crisp white bitmap text
    cx = x0 + pad_x
    cy = y0 + pad_y
    for ch in text:
        rows = GLYPHS.get(ch, GLYPHS[" "])
        for ry, bits in enumerate(rows):
            for rx in range(5):
                if bits & (1 << (4 - rx)):
                    px0 = cx + rx * scale
                    py0 = cy + ry * scale
                    for dy in range(scale):
                        py = py0 + dy
                        if 0 <= py < img_h:
                            row_off = py * img_w * 3
                            for dx in range(scale):
                                px = px0 + dx
                                if 0 <= px < img_w:
                                    idx = row_off + px * 3
                                    buf[idx] = 255
                                    buf[idx + 1] = 255
                                    buf[idx + 2] = 255
        cx += char_w


def stamp_contact_sheet(
    ffmpeg: str,
    ffprobe: str,
    sheet_path: Path,
    labels: list[str],
    cols: int,
    rows: int,
    padding: int = 4,
    margin: int = 4,
) -> bool:
    """Overlay crisp `#NNNN MM:SS` pills onto each populated tile of a contact sheet JPEG."""
    if not labels or not sheet_path.is_file():
        return False

    probe = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
            str(sheet_path),
        ],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0 or "x" not in probe.stdout:
        return False
    img_w, img_h = (int(v) for v in probe.stdout.strip().splitlines()[0].split("x", 1))

    dec = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(sheet_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
    )
    expected = img_w * img_h * 3
    if dec.returncode != 0 or len(dec.stdout) != expected:
        return False

    buf = bytearray(dec.stdout)
    tile_w = (img_w - 2 * margin - (cols - 1) * padding) / cols
    tile_h = (img_h - 2 * margin - (rows - 1) * padding) / rows
    scale = 2 if tile_w >= 260 else 1

    for idx, label in enumerate(labels[: cols * rows]):
        r, c = divmod(idx, cols)
        tx = int(round(margin + c * (tile_w + padding))) + 6
        ty = int(round(margin + r * (tile_h + padding))) + 6
        _draw_badge(buf, img_w, img_h, tx, ty, label, scale=scale)

    tmp_out = sheet_path.with_suffix(".stamped.jpg")
    enc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{img_w}x{img_h}",
            "-i",
            "-",
            "-frames:v",
            "1",
            "-q:v",
            "3",
            str(tmp_out),
        ],
        input=bytes(buf),
        capture_output=True,
    )
    if enc.returncode != 0 or not tmp_out.is_file():
        tmp_out.unlink(missing_ok=True)
        return False
    tmp_out.replace(sheet_path)
    return True
