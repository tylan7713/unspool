"""Tests for v0.7.0 Smart Adaptive Token-Budget Sampling (`--budget` / `--mode smart`)
and Multi-Video Cross-Synthesis (`unspool compare` + MCP `compare_runs`)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
from mcp import types
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image

from unspool.analysis import default_smart_budget, select_budgeted_shots
from unspool.compare import compare_runs
from unspool.core import run_batch, run_extract
from unspool.mcp_server import create_mcp_server
from unspool.media import UnspoolError


def test_default_smart_budget_scaling() -> None:
    assert default_smart_budget(15.0) == 16
    assert default_smart_budget(90.0) == 24
    assert default_smart_budget(600.0) == 32
    assert default_smart_budget(3600.0) == 48


def test_select_budgeted_shots_anchors_chapters_heatmap_and_gaps() -> None:
    # 40s synthetic 1fps stream with 2 color jumps at t=10 and t=25
    n = 40
    ts = np.arange(n, dtype=np.float64) + 0.5
    frames = np.zeros((n, 32, 32, 3), dtype=np.uint8)
    frames[:10] = [200, 30, 30]
    frames[10:25] = [30, 60, 220]
    frames[25:] = [30, 190, 80]

    chapters = [{"index": 1, "title": "Setup", "start_seconds": 15.0, "end_seconds": 30.0}]
    heatmap = [{"start_seconds": 32.0, "end_seconds": 36.0, "intensity": 0.95}]

    plan = select_budgeted_shots(
        ts,
        frames,
        budget=8,
        span_start=0.0,
        span_end=40.0,
        chapters=chapters,
        heatmap_peaks=heatmap,
    )
    assert len(plan) == 8
    reasons = {p["selection_reason"] for p in plan}
    assert "hook" in reasons
    assert "chapter" in reasons
    assert "heatmap_peak" in reasons
    assert "scene_peak" in reasons
    # Chronologically ordered
    starts = [p["shot_start_seconds"] for p in plan]
    assert starts == sorted(starts)


def test_smart_budget_anchors_hook_frame_inside_opening_5s() -> None:
    # 60s stream where first chapter doesn't start until t=30s and t=22s has high checkerboard sharpness
    n = 60
    ts = np.arange(n, dtype=np.float64) + 0.5
    frames = np.full((n, 32, 32, 3), 80, dtype=np.uint8)
    # Give t=22s razor-sharp checkerboard contrast inside the 0..30s opening interval
    checker = np.indices((32, 32)).sum(axis=0) % 2
    frames[22] = np.where(checker[..., None] == 0, 240, 10).astype(np.uint8)
    frames[30:] = [40, 120, 200]

    plan = select_budgeted_shots(
        ts,
        frames,
        budget=6,
        span_start=0.0,
        span_end=60.0,
        chapters=[
            {"index": 1, "title": "Intro", "start_seconds": 0.0, "end_seconds": 30.0},
            {"index": 2, "title": "Main", "start_seconds": 30.0, "end_seconds": 60.0},
        ],
    )
    assert plan[0]["selection_reason"] == "hook"
    assert plan[0]["selected_seconds"] <= 5.0


def test_smart_budget_pipeline_tight_and_generous_budgets(
    synthetic_reference_video: Path,
    tmp_path: Path,
) -> None:
    # Tight budget (3 frames on 4-shot video) strictly respects the cap
    tight = run_extract(
        source=str(synthetic_reference_video),
        out_dir=str(tmp_path / "tight"),
        preset="reference",
        mode="smart",
        budget=3,
        contact_sheet=True,
    )
    assert tight["ok"] is True
    assert tight["extraction_mode"] == "smart"
    assert tight["frame_count"] == 3
    assert tight["movie_barcode_path"] is not None
    assert Path(tight["movie_barcode_path"]).is_file()

    # Generous budget (8 frames on 4-shot 8s video) fills temporal gaps cleanly
    wide = run_extract(
        source=str(synthetic_reference_video),
        out_dir=str(tmp_path / "wide"),
        preset="reference",
        mode="smart",
        budget=8,
        contact_sheet=True,
    )
    assert wide["ok"] is True
    assert 5 <= wide["frame_count"] <= 8
    summary = json.loads(Path(wide["summary_path"]).read_text(encoding="utf-8"))
    reasons = {f["selection_reason"] for f in summary["frames"]}
    assert "hook" in reasons
    assert "gap_fill" in reasons or "scene_peak" in reasons


def test_batch_compare_and_visual_comparison_board(
    synthetic_reference_video: Path,
    synthetic_vertical_video: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "batch_runs"
    batch = run_batch(
        sources=[str(synthetic_reference_video), str(synthetic_vertical_video)],
        jobs=2,
        compare=True,
        out_dir=str(out_dir),
        preset="reference",
        mode="scene",
        contact_sheet=True,
    )
    assert batch["ok_count"] == 2
    assert "comparison" in batch

    comp = batch["comparison"]
    assert comp["ok"] is True
    assert comp["video_count"] == 2
    assert comp["benchmarks"]["cuts_per_minute"] is not None
    assert comp["benchmarks"]["hook_shot_seconds"] is not None
    assert comp["leaders"]["fastest_hook"] is not None
    assert len(comp["shared_colors"]) >= 1

    md_path = Path(comp["markdown_path"])
    assert md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "## Side-by-Side Metrics Matrix" in md_text
    assert "## Batch Benchmarks & Consensus Patterns" in md_text
    assert "![Comparison Board](comparison_board.jpg)" in md_text

    board_path = Path(comp["board_path"])
    assert board_path.is_file()
    with Image.open(board_path) as board:
        assert board.width == 1280
        assert board.height >= 300

    # Refuses < 2 runs cleanly
    with pytest.raises(UnspoolError, match="at least 2"):
        compare_runs([Path(batch["results"][0]["run_dir"])])


def test_mcp_compare_runs_with_budget_and_confinement(
    synthetic_reference_video: Path,
    synthetic_vertical_video: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "mcp_compare_root"
    server = create_mcp_server(
        out_dir=out_dir,
        allowed_local_dirs=[synthetic_reference_video.parent, synthetic_vertical_video.parent],
    )

    async def exercise() -> None:
        r1 = await server.call_tool(
            "unspool_video",
            {"source": str(synthetic_reference_video), "preset": "reference", "budget": 4, "include_images": False},
        )
        d1 = json.loads(r1.content[0].text)
        assert d1["extraction_mode"] == "smart"
        assert d1["frame_count"] == 4

        r2 = await server.call_tool(
            "unspool_video",
            {"source": str(synthetic_vertical_video), "preset": "reference", "include_images": False},
        )
        d2 = json.loads(r2.content[0].text)
        assert d2["ok"] is True

        # Compare all runs inside confined root -> returns JSON + live comparison_board.jpg ImageContent
        comp_res = await server.call_tool("compare_runs", {"include_board": True})
        assert len(comp_res.content) == 2
        assert isinstance(comp_res.content[0], types.TextContent)
        assert isinstance(comp_res.content[1], types.ImageContent)
        comp_data = json.loads(comp_res.content[0].text)
        assert comp_data["video_count"] == 2
        board_img = Image.open(io.BytesIO(base64.b64decode(comp_res.content[1].data)))
        assert board_img.width == 1280

        # Confinement check on compare_runs
        with pytest.raises(ToolError, match="Access denied"):
            await server.call_tool("compare_runs", {"run_dirs": ["../outside", Path(d1["run_dir"]).name]})

    asyncio.run(exercise())
