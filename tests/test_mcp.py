"""End-to-end tests for the native MCP server (`unspool mcp`), ImageContent payloads,
stdio ClientSession transport, and MCP security confinement."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import sys
from pathlib import Path

import pytest
from mcp import types
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image

from unspool.agents import build_mcp_server_config, format_mcp_setup_instructions
from unspool.mcp_server import create_mcp_server
from unspool.media import inspect_video, is_safe_public_url


def _decode_image_block(block: types.ImageContent) -> Image.Image:
    raw = base64.b64decode(block.data)
    return Image.open(io.BytesIO(raw))


def test_public_url_ssrf_validator() -> None:
    assert is_safe_public_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ") is True
    assert is_safe_public_url("https://www.instagram.com/reel/abc/") is True
    for blocked in (
        "http://localhost:8080/video.mp4",
        "http://127.0.0.1/video.mp4",
        "http://[::1]/video.mp4",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal.mp4",
        "http://192.168.1.1/cam.mp4",
        "http://printer.local/stream",
        "file:///etc/passwd",
    ):
        assert is_safe_public_url(blocked) is False


def test_inspect_local_video_and_mcp_config(synthetic_vertical_video: Path, tmp_path: Path) -> None:
    info = inspect_video(str(synthetic_vertical_video))
    assert info["ok"] is True
    assert info["is_url"] is False
    assert info["width"] == 360
    assert info["height"] == 640
    assert info["has_manual_captions"] is True
    assert "reel_vertical.srt" in info["sidecar_subtitles"]

    cfg = build_mcp_server_config(tmp_path)
    assert "unspool" in cfg["mcpServers"]
    assert "--out-dir" in cfg["mcpServers"]["unspool"]["args"]
    text = format_mcp_setup_instructions(tmp_path)
    assert "claude mcp add unspool" in text
    assert "mcpServers" in text


def test_mcp_all_tools_and_live_image_content(
    synthetic_reference_video: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "mcp_runs"
    server = create_mcp_server(
        out_dir=out_dir,
        allowed_local_dirs=[synthetic_reference_video.parent],
    )

    async def exercise() -> None:
        # 1. inspect_video
        res_inspect = await server.call_tool("inspect_video", {"source": str(synthetic_reference_video)})
        data_inspect = json.loads(res_inspect.content[0].text)
        assert data_inspect["ok"] is True
        assert data_inspect["width"] == 640

        # 2. unspool_video -> returns JSON TextContent + Contact Sheet ImageContent + Movie Barcode ImageContent
        res_unspool = await server.call_tool(
            "unspool_video",
            {"source": str(synthetic_reference_video), "preset": "reference"},
        )
        assert len(res_unspool.content) == 3
        assert isinstance(res_unspool.content[0], types.TextContent)
        assert isinstance(res_unspool.content[1], types.ImageContent)
        assert isinstance(res_unspool.content[2], types.ImageContent)

        unspool_data = json.loads(res_unspool.content[0].text)
        assert unspool_data["ok"] is True
        run_name = Path(unspool_data["run_dir"]).name

        sheet_img = _decode_image_block(res_unspool.content[1])
        assert sheet_img.width > 500
        barcode_img = _decode_image_block(res_unspool.content[2])
        assert barcode_img.width > 1000

        # 3. get_contact_sheet (by run name inside confined root)
        res_sheet = await server.call_tool("get_contact_sheet", {"run_dir": run_name, "sheet_index": 1})
        assert len(res_sheet.content) == 2
        assert isinstance(res_sheet.content[1], types.ImageContent)
        assert _decode_image_block(res_sheet.content[1]).width > 500

        # 4. zoom_video -> returns JSON + live zoomed ImageContent frames
        res_zoom = await server.call_tool(
            "zoom_video",
            {"run_dir": run_name, "timestamps": ["0:01", "0:05"], "width": 640},
        )
        zoom_data = json.loads(res_zoom.content[0].text)
        assert zoom_data["frame_count"] == 2
        assert zoom_data["images_returned"] == 2
        assert len(res_zoom.content) == 3
        assert isinstance(res_zoom.content[1], types.ImageContent)
        assert _decode_image_block(res_zoom.content[1]).width == 640

        # 5. extract_clip -> looping WebP saved in hero_clips/
        res_clip = await server.call_tool(
            "extract_clip",
            {"run_dir": run_name, "shot": 2, "format": "webp", "hero": True},
        )
        clip_data = json.loads(res_clip.content[0].text)
        assert clip_data["clip_count"] == 1
        assert Path(clip_data["clips"][0]["path"]).is_file()

        # 6. get_telemetry (sections + transcript query)
        res_tel = await server.call_tool("get_telemetry", {"run_dir": run_name, "section": "audio"})
        tel_data = json.loads(res_tel.content[0].text)
        assert 114.0 <= tel_data["audio"]["estimated_bpm"] <= 126.0

        # 7. clean_run -> preserves movie_barcode.jpg and hero_clips/
        res_clean = await server.call_tool("clean_run", {"run_dir": run_name})
        clean_data = json.loads(res_clean.content[0].text)
        assert clean_data["ok"] is True
        run_path = out_dir / run_name
        assert (run_path / "movie_barcode.jpg").is_file()
        assert (run_path / "hero_clips").is_dir()
        assert not (run_path / "frames").exists()

    asyncio.run(exercise())


def test_mcp_security_confinement_and_ssrf(tmp_path: Path) -> None:
    out_dir = tmp_path / "confined_root"
    outside = tmp_path / "outside_secret_dir"
    outside.mkdir()
    (outside / "summary.json").write_text("{}", encoding="utf-8")
    (outside / "video.mp4").write_bytes(b"fake")

    server = create_mcp_server(out_dir=out_dir)

    async def check_blocks() -> None:
        # Path traversal attempt
        with pytest.raises(ToolError, match="Access denied"):
            await server.call_tool("clean_run", {"run_dir": "../outside_secret_dir"})

        # Absolute path outside confined root
        with pytest.raises(ToolError, match="Access denied"):
            await server.call_tool("get_contact_sheet", {"run_dir": str(outside), "sheet_index": 1})

        # SSRF loopback URL
        with pytest.raises(ToolError, match="non-public URL"):
            await server.call_tool("inspect_video", {"source": "http://127.0.0.1:8080/internal"})

        # Unsupported scheme
        with pytest.raises(ToolError, match="Unsupported URL scheme"):
            await server.call_tool("unspool_video", {"source": "file:///etc/passwd"})

    asyncio.run(check_blocks())


def test_mcp_stdio_wire_protocol_end_to_end(
    synthetic_vertical_video: Path,
    tmp_path: Path,
) -> None:
    """Spawn `python -m unspool mcp` over real stdio and connect with the official MCP ClientSession."""
    out_dir = tmp_path / "stdio_runs"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")
    env["UNSPOOL_NO_UPDATE_CHECK"] = "1"

    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "unspool",
            "mcp",
            "--out-dir",
            str(out_dir),
            "--allow-local-dir",
            str(synthetic_vertical_video.parent),
        ],
        env=env,
    )

    async def run_client() -> None:
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                init_res = await session.initialize()
                assert init_res.server_info.name == "unspool"

                tools_res = await session.list_tools()
                tool_names = {t.name for t in tools_res.tools}
                assert {
                    "inspect_video",
                    "unspool_video",
                    "get_contact_sheet",
                    "zoom_video",
                    "extract_clip",
                    "get_telemetry",
                    "compare_runs",
                    "list_runs",
                    "search_library",
                    "clean_run",
                }.issubset(tool_names)

                res = await session.call_tool(
                    "inspect_video",
                    {"source": str(synthetic_vertical_video)},
                )
                assert not res.is_error
                payload = json.loads(res.content[0].text)
                assert payload["ok"] is True
                assert payload["width"] == 360

    asyncio.run(run_client())
