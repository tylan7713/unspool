"""Tests for v0.9.0 Persistent SQLite FTS5 Video Library, Perceptual Color Search & URL Caching."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest

from unspool import core as core_mod
from unspool.clean import clean_runs
from unspool.core import run_extract
from unspool.library import (
    canonical_source_key,
    index_directory,
    index_run,
    list_library,
    prune_missing_runs,
    search_library,
)
from unspool.mcp_server import create_mcp_server


def test_canonical_source_key_normalizes_youtube_instagram_and_tracking() -> None:
    k1, p1, v1 = canonical_source_key("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s")
    k2, p2, v2 = canonical_source_key("https://youtu.be/dQw4w9WgXcQ?si=sharetoken")
    k3, p3, v3 = canonical_source_key("https://www.youtube.com/shorts/dQw4w9WgXcQ")
    assert k1 == k2 == k3 == "youtube:dQw4w9WgXcQ"
    assert p1 == p2 == p3 == "youtube"
    assert v1 == v2 == v3 == "dQw4w9WgXcQ"

    ig1, _, _ = canonical_source_key("https://www.instagram.com/reel/CxYz123/?igsh=abc")
    ig2, _, _ = canonical_source_key("https://www.instagram.com/p/CxYz123/")
    assert ig1 == ig2 == "instagram:CxYz123"

    g1, _, _ = canonical_source_key("https://vimeo.com/123456?utm_source=twitter&fbclid=xyz")
    g2, _, _ = canonical_source_key("https://vimeo.com/123456")
    assert g1 == g2


def test_url_download_cache_hit_skips_redownload(
    synthetic_reference_video: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "library.db"
    seed_run = tmp_path / "runs" / "20270101_seed"
    seed_run.mkdir(parents=True)
    cached_mp4 = seed_run / "video.mp4"
    shutil.copy2(synthetic_reference_video, cached_mp4)
    (seed_run / "video.info.json").write_text(
        json.dumps({
            "id": "dQw4w9WgXcQ",
            "extractor_key": "Youtube",
            "title": "Cached Reference Reel",
            "uploader": "TestCreator",
            "webpage_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        }),
        encoding="utf-8",
    )
    (seed_run / "video.en.vtt").write_text(
        "WEBVTT\n\n00:00:00.500 --> 00:00:02.000\nCached subtitle line\n",
        encoding="utf-8",
    )
    (seed_run / "summary.json").write_text(
        json.dumps({
            "preset": "reference",
            "source": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "video_path": str(cached_mp4),
            "was_sliced": False,
            "metadata": {
                "title": "Cached Reference Reel",
                "platform": "Youtube",
                "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            },
        }),
        encoding="utf-8",
    )
    index_run(seed_run, db_path=db_path)

    download_called = False

    def fail_if_downloaded(*_args, **_kwargs):
        nonlocal download_called
        download_called = True
        raise AssertionError("download_media should not have been called on cache hit!")

    orig_require = core_mod.require_binary
    monkeypatch.setattr(
        core_mod,
        "require_binary",
        lambda name: "/usr/bin/yt-dlp" if name == "yt-dlp" else orig_require(name),
    )
    monkeypatch.setattr(core_mod, "download_media", fail_if_downloaded)

    # Re-run using a different URL variant (youtu.be + tracking param) -> instant cache hit!
    res = run_extract(
        source="https://youtu.be/dQw4w9WgXcQ?si=tracking123",
        out_dir=str(tmp_path / "runs"),
        preset="reference",
        mode="smart",
        budget=4,
        contact_sheet=True,
        use_cache=True,
        library_db=db_path,
    )
    assert download_called is False
    assert res["ok"] is True
    assert res["cache_hit"] is True
    assert res["cached_from"] == str(seed_run.resolve())
    assert res["frame_count"] == 4
    assert "Cached subtitle line" in Path(res["transcript_path"]).read_text(encoding="utf-8")

    # Verify use_cache=False bypasses cache and attempts fresh download
    with pytest.raises(AssertionError, match="should not have been called"):
        run_extract(
            source="https://youtu.be/dQw4w9WgXcQ",
            out_dir=str(tmp_path / "runs"),
            preset="reference",
            use_cache=False,
            library_db=db_path,
        )
    assert download_called is True


def test_library_fts5_filters_color_and_cleaned_run_persistence(
    synthetic_reference_video: Path,
    synthetic_vertical_video: Path,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "vault.db"
    runs_dir = tmp_path / "runs"

    r1 = run_extract(
        source=str(synthetic_reference_video),
        out_dir=str(runs_dir),
        preset="reference",
        mode="scene",
        contact_sheet=True,
        library_db=db_path,
    )
    r2 = run_extract(
        source=str(synthetic_vertical_video),
        out_dir=str(runs_dir),
        preset="tutorial",
        mode="scene",
        telemetry=True,
        contact_sheet=True,
        library_db=db_path,
    )

    run1_dir = Path(r1["run_dir"])
    run2_dir = Path(r2["run_dir"])

    # Simulate an agent writing reference.md and then cleaning raw media
    (run1_dir / "reference.md").write_text(
        "---\ntitle: \"Kinetic Reel\"\n---\n\n## Reusable Rules\nUse crisp whip pan easing and C++ 0:12 sync.\n",
        encoding="utf-8",
    )
    clean_runs([run1_dir], db_path=db_path)

    # 1. FTS5 finds cleaned run's reference.md notes & survives tricky FTS5 punctuation
    q_whip = search_library("whip pan", db_path=db_path)
    assert q_whip["count"] == 1
    assert q_whip["results"][0]["run_dir"] == str(run1_dir)
    assert q_whip["results"][0]["has_reference_md"] is True
    assert q_whip["results"][0]["has_video"] is False
    # Previously measured BPM & colors survive cleaning!
    assert q_whip["results"][0]["estimated_bpm"] is not None
    assert 114.0 <= q_whip["results"][0]["estimated_bpm"] <= 126.0

    q_punct = search_library("C++ 0:12", db_path=db_path)
    assert q_punct["count"] == 1

    # 2. FTS5 searches sidecar transcript on run 2
    q_trans = search_library("Purple vertical", db_path=db_path)
    assert q_trans["count"] == 1
    assert q_trans["results"][0]["run_dir"] == str(run2_dir)

    # 3. Structured metric & notes filters
    q_bpm = search_library(db_path=db_path, min_bpm=110, max_bpm=130, min_beat_sync=60, has_notes=True)
    assert [r["run_dir"] for r in q_bpm["results"]] == [str(run1_dir)]

    # 4. Perceptual HEX color search (crimson red -> run 1, purple -> run 2)
    q_red = search_library(db_path=db_path, color_hex="#D92626")
    assert q_red["count"] == 1
    assert q_red["results"][0]["run_dir"] == str(run1_dir)

    q_purple = search_library(db_path=db_path, color_hex="#7C3AED")
    assert q_purple["count"] == 1
    assert q_purple["results"][0]["run_dir"] == str(run2_dir)

    # 5. Pruning deleted directories cleans stale rows
    shutil.rmtree(run2_dir)
    pruned = prune_missing_runs(db_path=db_path)
    assert pruned == 1
    listed = list_library(db_path=db_path)
    assert listed["count"] == 1
    assert listed["results"][0]["run_dir"] == str(run1_dir)


def test_mcp_list_runs_and_search_library_confined(
    synthetic_reference_video: Path,
    synthetic_vertical_video: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "mcp_vault"
    server = create_mcp_server(
        out_dir=out_dir,
        allowed_local_dirs=[synthetic_reference_video.parent, synthetic_vertical_video.parent],
    )

    async def exercise() -> None:
        res1 = await server.call_tool(
            "unspool_video",
            {"source": str(synthetic_reference_video), "preset": "reference", "include_images": False},
        )
        run1 = Path(json.loads(res1.content[0].text)["run_dir"])
        (run1 / "reference.md").write_text("# Ref\nSnappy beat-synced kinetic typography\n", encoding="utf-8")

        await server.call_tool(
            "unspool_video",
            {"source": str(synthetic_vertical_video), "preset": "tutorial", "include_images": False},
        )

        listed = json.loads((await server.call_tool("list_runs", {})).content[0].text)
        assert listed["count"] == 2

        found = json.loads(
            (
                await server.call_tool(
                    "search_library",
                    {"query": "kinetic typography", "min_bpm": 110, "color_hex": "#D92626"},
                )
            ).content[0].text
        )
        assert found["count"] == 1
        assert found["results"][0]["run_name"] == run1.name

    asyncio.run(exercise())


def test_index_directory_traverses_nested_subdirectories_and_skips_hidden(tmp_path: Path) -> None:
    db_path = tmp_path / "nested.db"
    root = tmp_path / "archive"
    yt_run = root / "youtube" / "20270102_yt_abc12345"
    ig_run = root / "instagram" / "20270102_reel_xyz"
    hidden_run = root / ".hidden" / "20270102_skip"
    for d, title, desc in (
        (yt_run, "YouTube UI Tips", ""),
        (ig_run, "Video by zanderwhitehurst", "Stop adding borders to cards\nMore text"),
        (hidden_run, "Should Be Skipped", ""),
    ):
        d.mkdir(parents=True)
        (d / "summary.json").write_text(
            json.dumps({
                "preset": "reference",
                "source": f"https://example.com/{d.name}",
                "metadata": {"title": title, "description": desc, "platform": "Instagram"},
            }),
            encoding="utf-8",
        )

    res = index_directory(root, db_path=db_path)
    assert res["indexed_count"] == 2
    assert str(yt_run.resolve()) in res["indexed"]
    assert str(ig_run.resolve()) in res["indexed"]
    assert str(hidden_run.resolve()) not in res["indexed"]

    listed = list_library(db_path=db_path)
    titles = {item["title"] for item in listed["results"]}
    assert "YouTube UI Tips" in titles
    assert "Stop adding borders to cards (@zanderwhitehurst)" in titles
