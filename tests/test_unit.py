"""Fast unit tests for utilities, subtitles, doctor, updater, agents, and single-source SKILL.md."""

from __future__ import annotations

from pathlib import Path

import pytest

from unspool import media as media_mod
from unspool.agents import install_agent_skills, load_skill_md, uninstall_agent_skills
from unspool.doctor import check_dependencies, check_yt_dlp_staleness
from unspool.media import (
    UnspoolError,
    download_media,
    extract_chapters,
    extract_heatmap_peaks,
    format_time,
    make_run_dir,
    parse_time,
    resolve_display_title,
)
from unspool.sheets import choose_sheet_grid
from unspool.transcript import parse_subtitle_cues, select_best_subtitle
from unspool.updater import is_newer, parse_version
from unspool.zoom import parse_shot_list, parse_time_range


def test_parse_and_format_time() -> None:
    assert parse_time("12") == 12.0
    assert parse_time("1:05") == 65.0
    assert parse_time("01:02:03.5") == 3723.5
    assert format_time(65.25, include_ms=True) == "01:05.25"
    assert format_time(65.25, include_ms=False) == "01:05"
    assert format_time(3661.0, include_ms=False) == "01:01:01"
    with pytest.raises(ValueError):
        parse_time("-5")
    with pytest.raises(ValueError):
        parse_time("1:2:3:4")


def test_parse_range_and_shots() -> None:
    assert parse_time_range("0:04-0:07") == (4.0, 7.0)
    assert parse_time_range("12.5-18") == (12.5, 18.0)
    with pytest.raises(ValueError):
        parse_time_range("0:07-0:04")
    assert parse_shot_list("2, 5, 2, 8") == [2, 5, 8]
    with pytest.raises(ValueError):
        parse_shot_list("0")


def test_choose_sheet_grid_aspect_aware() -> None:
    assert choose_sheet_grid(720, 1280) == (5, 2)  # Vertical 9:16 Reel
    assert choose_sheet_grid(1080, 1080) == (4, 3)  # Square
    assert choose_sheet_grid(1280, 720) == (4, 4)  # Landscape 16:9
    assert choose_sheet_grid(720, 1280, explicit_grid=(3, 3)) == (3, 3)


def test_parse_vtt_rolling_dedup_and_srt(tmp_path: Path) -> None:
    vtt = tmp_path / "rolling.vtt"
    vtt.write_text(
        "WEBVTT\nKind: captions\nLanguage: en\n\n"
        "00:00:00.000 --> 00:00:02.000\nHello world\n\n"
        "00:00:02.000 --> 00:00:04.000\nHello world this is unspool\n\n"
        "00:00:04.000 --> 00:00:06.000\nthis is unspool v0.5\n",
        encoding="utf-8",
    )
    cues = parse_subtitle_cues(vtt)
    assert [c["text"] for c in cues] == ["Hello world", "this is unspool", "v0.5"]

    srt = tmp_path / "sample.srt"
    srt.write_text(
        "1\n00:00:01,500 --> 00:00:03,250\nFirst <i>caption</i> line\n\n"
        "2\n00:00:04,000 --> 00:00:05,000\nSecond &amp; final line\n",
        encoding="utf-8",
    )
    srt_cues = parse_subtitle_cues(srt)
    assert len(srt_cues) == 2
    assert srt_cues[0]["start"] == 1.5
    assert srt_cues[0]["text"] == "First caption line"
    assert srt_cues[1]["text"] == "Second & final line"


def test_select_best_subtitle_prefers_manual_over_auto(tmp_path: Path) -> None:
    auto_vtt = tmp_path / "video.en-orig.vtt"
    manual_vtt = tmp_path / "video.en.vtt"
    auto_vtt.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nauto\n", encoding="utf-8")
    manual_vtt.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nmanual\n", encoding="utf-8")
    info = {
        "subtitles": {"en": [{"ext": "vtt"}]},
        "automatic_captions": {"en-orig": [{"ext": "vtt"}]},
    }
    chosen, kind = select_best_subtitle(tmp_path, info=info)
    assert chosen == manual_vtt
    assert kind == "manual"


def test_chapters_and_heatmap_peaks() -> None:
    info = {
        "chapters": [
            {"title": "Intro", "start_time": 0, "end_time": 15},
            {"title": "Color Grade", "start_time": 15, "end_time": 60},
        ],
        "heatmap": [
            {"start_time": 0, "end_time": 5, "value": 0.2},
            {"start_time": 10, "end_time": 15, "value": 0.95},
            {"start_time": 12, "end_time": 17, "value": 0.90},  # adjacent duplicate suppressed
            {"start_time": 40, "end_time": 45, "value": 0.82},
        ],
    }
    chapters = extract_chapters(info)
    assert len(chapters) == 2
    assert chapters[1]["title"] == "Color Grade"

    peaks = extract_heatmap_peaks(info, top_n=5)
    assert len(peaks) == 2
    assert peaks[0]["intensity"] == 0.95
    assert peaks[1]["intensity"] == 0.82


def test_skill_md_single_source_in_sync() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    root_skill = (repo_root / "SKILL.md").read_text(encoding="utf-8")
    assert root_skill == load_skill_md()


def test_universal_agent_install_and_uninstall(tmp_path: Path) -> None:
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".cursor").mkdir()
    written = install_agent_skills(home=tmp_path)
    names = {str(p.relative_to(tmp_path)) for p in written}
    assert ".agents/skills/unspool/SKILL.md" in names
    assert ".claude/skills/unspool/SKILL.md" in names
    assert ".cursor/skills/unspool/SKILL.md" in names
    assert ".copilot/skills/unspool/SKILL.md" not in names

    removed = uninstall_agent_skills(home=tmp_path)
    assert len(removed) == len(written)
    for p in written:
        assert not p.exists()


def test_doctor_and_updater_helpers() -> None:
    report = check_dependencies()
    assert "packages" in report
    assert report["packages"]["pillow"] is not None
    assert report["packages"]["numpy"] is not None
    assert "js_runtimes" in report

    stale = check_yt_dlp_staleness("2020.01.01", max_age_days=45)
    assert stale is not None and stale["stale"] is True

    assert parse_version("v0.5.0") == (0, 5, 0)
    assert is_newer("0.5.0", "0.4.2") is True
    assert is_newer("0.4.2", "0.5.0") is False


def test_youtube_slugs_and_instagram_display_titles(tmp_path: Path) -> None:
    d_watch = make_run_dir(tmp_path, "https://www.youtube.com/watch?v=HE4rLEQpiXY&t=12")
    d_short = make_run_dir(tmp_path, "https://youtu.be/8pMUkEbAM7g?si=abc")
    d_shorts = make_run_dir(tmp_path, "https://www.youtube.com/shorts/SfX43uIubj4")
    d_ig = make_run_dir(tmp_path, "https://www.instagram.com/reel/DABHlSOASqt/")
    assert d_watch.name.endswith("_yt_HE4rLEQpiXY")
    assert d_short.name.endswith("_yt_8pMUkEbAM7g")
    assert d_shorts.name.endswith("_yt_SfX43uIubj4")
    assert d_ig.name.endswith("_reel_DABHlSOASqt")

    assert (
        resolve_display_title({
            "title": "Video by zanderwhitehurst",
            "description": "#uidesign #ux\nStop designing custom icons\n\nMore details...",
        })
        == "Stop designing custom icons (@zanderwhitehurst)"
    )
    assert (
        resolve_display_title({
            "title": "Video by figma",
            "description": "A" * 90,
        })
        == f"{'A' * 69}... (@figma)"
    )
    assert resolve_display_title({"title": "Video by uiadrian", "description": "#figma #ui"}) == "Video by uiadrian"
    assert resolve_display_title({"title": "4 UI Design Hacks", "description": "Other line"}) == "4 UI Design Hacks"


def test_download_media_recovers_from_subtitle_429(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run_sub429"
    run_dir.mkdir()
    calls: list[list[str]] = []

    def fake_run_cmd(cmd: list[str], timeout: float | None = None):
        calls.append(cmd)
        if "--write-subs" in cmd:
            raise UnspoolError(
                "Command failed (1): yt-dlp\n"
                "ERROR: Unable to download video subtitles for 'en': HTTP Error 429: Too Many Requests"
            )
        (run_dir / "video.mp4").write_bytes(b"fake-mp4")
        (run_dir / "video.info.json").write_text('{"title": "Recovered Video"}', encoding="utf-8")
        return None

    monkeypatch.setattr(media_mod, "run_cmd", fake_run_cmd)
    res = download_media(
        "yt-dlp",
        "https://www.youtube.com/watch?v=EcbgbKtOELY",
        run_dir,
        "en.*,en",
        720,
        False,
        8,
        None,
        None,
    )
    assert len(calls) == 2
    assert "--write-subs" in calls[0]
    assert "--write-subs" not in calls[1]
    assert res["video_path"] == run_dir / "video.mp4"
    assert res["info"]["title"] == "Recovered Video"
    assert res["subtitle_warning"] is not None
    assert "429" in res["subtitle_warning"]
