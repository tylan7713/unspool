"""End-to-end integration tests using synthetic ffmpeg-generated videos (zero network)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

from unspool.clean import clean_runs
from unspool.core import run_extract
from unspool.zoom import run_zoom


def test_reference_preset_creative_telemetry_zoom_and_clean(
    synthetic_reference_video: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "runs"
    result = run_extract(
        source=str(synthetic_reference_video),
        out_dir=str(out_dir),
        preset="reference",
        mode="scene",
        scene_threshold=0.25,
        shot_frame="sharpest",
        contact_sheet=True,
    )

    assert result["ok"] is True
    assert result["frame_count"] == 4
    run_dir = Path(result["run_dir"])

    # 1. Creative color telemetry & movie barcode
    telemetry = result["telemetry"]
    assert telemetry is not None
    color = telemetry["color"]
    assert len(color["palette"]) >= 3
    assert color["grade"]["contrast"] > 0
    assert color["grade"]["saturation"] > 20
    barcode_path = Path(result["movie_barcode_path"])
    assert barcode_path.is_file()
    with Image.open(barcode_path) as b_img:
        assert b_img.width > 1000
        assert b_img.height > 150

    # 2. Audio BPM (synthetic 120 BPM) & cut-to-beat alignment %
    audio = telemetry["audio"]
    assert audio is not None
    assert audio["estimated_bpm"] is not None
    assert 114.0 <= audio["estimated_bpm"] <= 126.0
    assert audio["bpm_confidence"] in ("high", "medium")
    assert audio["beat_alignment_pct"] is not None
    assert audio["beat_alignment_pct"] >= 66.0

    # 3. Pacing + per-shot motion & palettes in summary.json
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    shots = summary["pacing"]["shots"]
    assert len(shots) == 4
    # Static shots (1 & 3) should have much lower motion than moving shots (2 & 4)
    assert shots[0]["motion_label"] == "static"
    assert shots[1]["motion_score"] > shots[0]["motion_score"]
    assert all(len(s["palette"]) >= 1 for s in shots)
    # Clean-shot selection picks settled frames strictly inside the shot, not boundary t=0
    assert shots[0]["selected_seconds"] > 0.0

    # 4. Upgraded Pillow contact sheet with bottom waveform strip
    sheets = result["contact_sheets"]
    assert len(sheets) == 1
    assert sheets[0]["has_waveform"] is True
    sheet_path = Path(sheets[0]["path"])
    assert sheet_path.is_file()
    with Image.open(sheet_path) as s_img:
        assert s_img.width > 500
        assert s_img.height > 200

    # 5. Markdown contains Creative Telemetry & Movie Barcode
    md_text = Path(result["markdown_path"]).read_text(encoding="utf-8")
    assert "## Creative Telemetry (Auto-Measured)" in md_text
    assert "![Movie Barcode](movie_barcode.jpg)" in md_text
    assert "Cut-to-beat alignment" in md_text
    assert "estimated_bpm:" in md_text

    # 6. First-class `unspool zoom` workflows (timestamps, shots, range frames, WebP/GIF/MP4 hero clips)
    z_ts = run_zoom(run_dir, timestamps=[1.0, 5.0])
    assert z_ts["ok"] is True
    assert z_ts["frame_count"] == 2
    assert all(Path(f["path"]).is_file() for f in z_ts["frames"])

    z_shot = run_zoom(run_dir, shots=[2], hero=True)
    assert z_shot["frame_count"] == 1
    hero_frame_path = Path(z_shot["frames"][0]["path"])
    assert hero_frame_path.parent.name == "hero_frames"
    assert hero_frame_path.is_file()

    z_webp = run_zoom(run_dir, start=1.5, end=3.0, clip_format="webp", hero=True)
    assert z_webp["clip_count"] == 1
    hero_clip_path = Path(z_webp["clips"][0]["path"])
    assert hero_clip_path.parent.name == "hero_clips"
    assert hero_clip_path.is_file() and hero_clip_path.stat().st_size > 1000

    z_gif = run_zoom(run_dir, shots=[2], clip_format="gif")
    assert z_gif["clip_count"] == 1
    assert Path(z_gif["clips"][0]["path"]).is_file()

    z_mp4 = run_zoom(run_dir, start=4.0, end=5.5, fps=4, clip_format="mp4")
    assert z_mp4["frame_count"] >= 4
    assert z_mp4["clip_count"] == 1
    assert Path(z_mp4["clips"][0]["path"]).is_file()

    # Verify zoom history was appended to summary.json
    updated_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(updated_summary["zooms"]) == 5

    # 7. Safe cleanup protects reference.md, hero_frames/, hero_clips/, and movie_barcode.jpg
    ref_md = run_dir / "reference.md"
    ref_md.write_text("# Reference Spec\n", encoding="utf-8")
    cleaned = clean_runs([run_dir])
    assert cleaned["ok"] is True
    assert ref_md.is_file()
    assert hero_frame_path.is_file()
    assert hero_clip_path.is_file()
    assert barcode_path.is_file()
    assert not (run_dir / "frames").exists()
    assert not (run_dir / "contact_sheets").exists()
    assert not (run_dir / "zoom").exists()
    assert not (run_dir / "audio.mp3").exists()


def test_vertical_reel_sidecar_srt_and_webp_sheet(
    synthetic_vertical_video: Path,
    tmp_path: Path,
) -> None:
    result = run_extract(
        source=str(synthetic_vertical_video),
        out_dir=str(tmp_path / "vert_runs"),
        preset="reference",
        mode="scene",
        contact_sheet=True,
        sheet_format="webp",
    )
    assert result["ok"] is True
    assert result["transcript_source"] == "sidecar"
    transcript = Path(result["transcript_path"]).read_text(encoding="utf-8")
    assert "Purple vertical opener." in transcript
    assert "Cyan motion second shot." in transcript

    sheets = result["contact_sheets"]
    assert len(sheets) == 1
    assert sheets[0]["format"] == "webp"
    assert Path(sheets[0]["path"]).suffix == ".webp"


def test_cli_entrypoints_smoke() -> None:
    ver = subprocess.run([sys.executable, "-m", "unspool", "--version"], capture_output=True, text=True, check=True)
    assert "0.7.0" in ver.stdout

    doc = subprocess.run([sys.executable, "-m", "unspool", "doctor", "--json"], capture_output=True, text=True)
    payload = json.loads(doc.stdout)
    assert "found" in payload and "js_runtimes" in payload

    lst = subprocess.run([sys.executable, "-m", "unspool", "init-agent", "--list"], capture_output=True, text=True, check=True)
    assert "Claude Code" in lst.stdout and "Cursor" in lst.stdout
