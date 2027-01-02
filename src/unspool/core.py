"""High-level extraction & parallel batch orchestration (plus backwards-compatible re-exports)."""

from __future__ import annotations

import contextlib
import json
import math
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .analysis import (
    analyze_audio_and_beats,
    compute_grade_tokens,
    compute_pacing_stats,
    default_smart_budget,
    extract_palette_from_rgb,
    render_movie_barcode,
    sample_video_stream,
    select_budgeted_shots,
)
from .clean import clean_runs
from .compare import compare_runs
from .doctor import check_dependencies, detect_transcribers
from .extract import (
    extract_carousel_items,
    extract_clean_scene_frames,
    extract_frames,
    extract_smart_budget_frames,
    extract_timestamps,
)
from .library import (
    canonical_source_key,
    index_directory,
    index_run,
    list_library,
    lookup_cached_media,
    materialize_cached_media,
    search_library,
)
from .markdown import write_training_markdown
from .media import (
    IMAGE_EXTS,
    VIDEO_EXTS,
    UnspoolError,
    detect_crop_box,
    download_media,
    download_video,
    ensure_path,
    expand_playlist,
    extract_audio,
    extract_chapters,
    extract_heatmap_peaks,
    extract_sponsorblock_segments,
    extract_top_comments,
    format_bytes,
    format_time,
    get_version,
    inspect_video,
    install_hints,
    is_instagram_post_url,
    is_safe_public_url,
    is_url,
    make_run_dir,
    parse_frame_rate,
    parse_time,
    probe_video,
    require_binary,
    resolve_display_title,
    run_cmd,
    trim_clip,
    yaml_escape,
)
from .ocr import detect_ocr_backends, run_ocr_on_frames
from .sheets import build_contact_sheets, choose_sheet_grid
from .transcript import (
    align_spoken_text,
    parse_subtitle_cues,
    parse_vtt_cues,
    select_best_subtitle,
    transcribe_audio_local,
    write_transcript,
)
from .zoom import run_zoom


def run_extract(
    source: str,
    out_dir: str = "./unspool-runs",
    preset: str = "tutorial",
    mode: str = "fps",
    fps: float = 1.0,
    scene_threshold: float = 0.25,
    shot_frame: str = "sharpest",
    budget: int = 0,
    telemetry: bool | None = None,
    max_frames: int = 0,
    width: int = 1024,
    max_height: int = 720,
    video_only: bool = False,
    concurrent_fragments: int = 8,
    start: float | None = None,
    end: float | None = None,
    timestamps: list[float] | None = None,
    dedup: bool = False,
    ocr: str = "off",
    autocrop: bool = False,
    sponsorblock: str = "off",
    comments: int = 0,
    carousel: bool = False,
    use_cache: bool = True,
    library_db: str | Path | None = None,
    transcribe: str = "off",
    save_clip: bool = False,
    contact_sheet: bool = False,
    sheet_grid: tuple[int, int] | None = None,
    tile_width: int = 384,
    sheet_format: str = "jpg",
    no_frames: bool = False,
    audio: bool = False,
    sub_langs: str = "en.*,en",
    cookies: str | None = None,
    cookies_from_browser: str | None = None,
    ffmpeg_threads: int = 0,
) -> dict:
    if fps <= 0:
        raise UnspoolError("--fps must be > 0.")
    if width < 0:
        raise UnspoolError("--width must be >= 0.")
    if max_height < 0:
        raise UnspoolError("--max-height must be >= 0.")
    if not 0.0 < scene_threshold < 1.0:
        raise UnspoolError("--scene-threshold must be between 0 and 1.")
    if shot_frame not in ("sharpest", "midpoint", "cut"):
        raise UnspoolError("--shot-frame must be 'sharpest', 'midpoint', or 'cut'.")
    if budget < 0:
        raise UnspoolError("--budget must be >= 0.")
    if sponsorblock not in ("off", "mark", "remove"):
        raise UnspoolError("--sponsorblock must be 'off', 'mark', or 'remove'.")
    if ocr not in ("off", "auto", "vision", "tesseract"):
        raise UnspoolError("--ocr must be 'off', 'auto', 'vision', or 'tesseract'.")
    if comments < 0:
        raise UnspoolError("--comments must be >= 0.")
    if start is not None and end is not None and end <= start:
        raise UnspoolError("--end must be greater than --start.")

    telemetry_enabled = (preset == "reference") if telemetry is None else bool(telemetry)

    ffmpeg = require_binary("ffmpeg")
    ffprobe = require_binary("ffprobe")
    run_dir = make_run_dir(Path(out_dir).expanduser(), source)

    info: dict = {}
    was_sliced = False
    is_carousel = False
    carousel_items: list[Path] = []
    video_path: Path | None = None
    cache_hit = False
    cached_from: str | None = None
    subtitle_warning: str | None = None
    db_path_resolved = Path(library_db).expanduser().resolve() if library_db else None
    try:
        if is_url(source):
            can_use_cache = (
                use_cache
                and not carousel
                and not is_instagram_post_url(source)
                and sponsorblock != "remove"
            )
            cached = (
                lookup_cached_media(source, db_path=db_path_resolved, require_comments=comments > 0)
                if can_use_cache
                else None
            )
            if cached is not None:
                video_path, info = materialize_cached_media(cached, run_dir)
                cache_hit = True
                cached_from = str(cached["cached_run_dir"])
            else:
                yt_dlp = require_binary("yt-dlp")
                dl = download_media(
                    yt_dlp,
                    source,
                    run_dir,
                    sub_langs,
                    max_height,
                    video_only,
                    concurrent_fragments,
                    cookies,
                    cookies_from_browser,
                    start=start,
                    end=end,
                    sponsorblock=sponsorblock,
                    comments=comments,
                    carousel=carousel,
                )
                video_path = dl["video_path"]
                info = dl["info"]
                was_sliced = dl["was_sliced"]
                is_carousel = dl["carousel"]
                carousel_items = dl["carousel_items"]
                subtitle_warning = dl.get("subtitle_warning")
        else:
            local_src = Path(source).expanduser().resolve()
            if local_src.is_dir():
                carousel_items = sorted(
                    p for p in local_src.iterdir()
                    if p.is_file() and p.suffix.lower() in (VIDEO_EXTS | IMAGE_EXTS)
                )
                if not carousel_items:
                    raise UnspoolError(f"No video or image files found in directory: {local_src}")
                is_carousel = True
                video_path = next((p for p in carousel_items if p.suffix.lower() in VIDEO_EXTS), None)
            elif local_src.is_file():
                video_path = local_src
            else:
                raise UnspoolError(f"Local file or directory not found: {local_src}")
    except Exception:
        if run_dir.exists() and not any(run_dir.iterdir()):
            run_dir.rmdir()
        raise

    chapters = extract_chapters(info)
    heatmap_peaks = extract_heatmap_peaks(info)
    sponsorblock_segments = extract_sponsorblock_segments(info)
    top_comments = extract_top_comments(info, limit=comments or 20) if info.get("comments") else []

    if is_carousel:
        frames, carousel_slides = (
            ([], [])
            if no_frames
            else extract_carousel_items(
                ffmpeg,
                ffprobe,
                carousel_items,
                run_dir / "frames",
                width=width,
                mode=mode,
                fps=fps,
                scene_threshold=scene_threshold,
                ffmpeg_threads=ffmpeg_threads,
            )
        )
        ocr_result = run_ocr_on_frames(frames, backend=ocr) if (ocr != "off" and frames) else None
        first_w = next((s.get("width") for s in carousel_slides if s.get("width")), None)
        first_h = next((s.get("height") for s in carousel_slides if s.get("height")), None)
        contact_sheets: list[dict] = []
        if contact_sheet and frames:
            cols, rows = choose_sheet_grid(first_w, first_h, explicit_grid=sheet_grid)
            contact_sheets = build_contact_sheets(
                frames,
                run_dir / "contact_sheets",
                cols=cols,
                rows=rows,
                tile_width=tile_width,
                sheet_format=sheet_format,
                audio_analysis=None,
            )
        total_dur = round(sum(float(s.get("duration_seconds") or 1.0) for s in carousel_slides), 2)
        metadata = {
            "title": resolve_display_title(info, Path(source).name),
            "uploader": info.get("uploader") or info.get("channel"),
            "platform": info.get("extractor_key") or info.get("extractor") or "local",
            "upload_date": info.get("upload_date"),
            "url": info.get("webpage_url") or source,
            "tags": info.get("tags") or [],
            "chapters": chapters,
            "heatmap_peaks": heatmap_peaks,
            "sponsorblock_segments": sponsorblock_segments,
            "comments": top_comments,
            "carousel_slides": carousel_slides,
            "description": (info.get("description") or "")[:3000],
            "duration": total_dur,
            "width": first_w,
            "height": first_h,
            "source_fps": None,
        }
        markdown_path = write_training_markdown(
            run_dir / "video.md",
            metadata,
            [],
            frames,
            contact_sheets,
            None,
            "carousel",
            preset=preset,
            ocr_result=ocr_result,
        )
        summary = {
            "ok": True,
            "preset": preset,
            "source": source,
            "run_dir": str(run_dir),
            "markdown_path": str(markdown_path),
            "video_path": str(video_path) if video_path else None,
            "video_time_origin": 0.0,
            "carousel": True,
            "slide_count": len(carousel_slides),
            "clip_path": None,
            "audio_path": None,
            "transcript_path": None,
            "transcript_source": None,
            "transcription_note": None,
            "frames_dir": str(run_dir / "frames") if frames else None,
            "movie_barcode_path": None,
            "contact_sheets": contact_sheets,
            "extraction_mode": "carousel",
            "shot_frame": None,
            "crop_box": None,
            "dedup": False,
            "frame_count": len(frames),
            "chapter_count": len(chapters),
            "pacing": None,
            "telemetry": None,
            "ocr": ocr_result,
            "metadata": metadata,
        }
        summary_path = run_dir / "summary.json"
        summary_path.write_text(json.dumps({**summary, "frames": frames}, indent=2) + "\n", encoding="utf-8")
        with contextlib.suppress(OSError, sqlite3.Error):
            index_run(run_dir, db_path=db_path_resolved)
        return {**summary, "summary_path": str(summary_path)}

    assert video_path is not None  # noqa: S101
    probe = probe_video(ffprobe, video_path)
    if was_sliced:
        local_start: float | None = None
        local_end: float | None = None
        abs_origin = start or 0.0
        local_offset = start or 0.0
    else:
        local_start = start
        local_end = end
        abs_origin = start or 0.0
        local_offset = 0.0

    orig_duration = (
        float(info.get("duration") or 0.0)
        if was_sliced and info.get("duration")
        else (abs_origin + probe["duration"] if was_sliced else probe["duration"])
    )
    span_duration = (
        (end - (start or 0.0))
        if (end is not None and not was_sliced)
        else probe["duration"] if was_sliced else max(0.0, probe["duration"] - (start or 0.0))
    )

    crop_box: dict | None = None
    crop_filter: str | None = None
    if autocrop and probe.get("width") and probe.get("height"):
        crop_box = detect_crop_box(
            ffmpeg,
            video_path,
            int(probe["width"]),
            int(probe["height"]),
            float(probe.get("duration") or 0.0),
            local_start=local_start,
            local_end=local_end,
            ffmpeg_threads=ffmpeg_threads,
        )
        if crop_box:
            crop_filter = crop_box["filter"]

    eff_width = crop_box["width"] if crop_box else probe.get("width")
    eff_height = crop_box["height"] if crop_box else probe.get("height")

    clip_path: Path | None = None
    if save_clip and (start is not None or end is not None):
        clip_path = trim_clip(ffmpeg, video_path, run_dir / "clip.mp4", local_start, local_end, ffmpeg_threads)

    cues: list[dict] = []
    transcript_path: Path | None = None
    transcript_source: str | None = None
    transcription_note: str | None = subtitle_warning
    sub_path, caption_kind = select_best_subtitle(run_dir, video_path=video_path, info=info)
    if sub_path is not None:
        raw_cues = parse_subtitle_cues(sub_path)
        transcript_path = run_dir / "transcript.txt"
        cues = write_transcript(raw_cues, transcript_path, start, end)
        transcript_source = caption_kind or "captions"
        transcription_note = None

    audio_path: Path | None = None
    if (audio or not cues or transcribe != "off") and probe.get("audio_codec"):
        audio_path = extract_audio(ffmpeg, video_path, run_dir / "audio.mp3", local_start, local_end, ffmpeg_threads)

    if not cues and audio_path is not None and transcribe != "off":
        asr_vtt, used_backend, asr_note = transcribe_audio_local(audio_path, run_dir, backend=transcribe)
        if asr_vtt is not None:
            raw_cues = parse_subtitle_cues(asr_vtt)
            transcript_path = run_dir / "transcript.txt"
            cues = write_transcript(raw_cues, transcript_path, start, end)
            transcript_source = used_backend
            transcription_note = asr_note
        elif asr_note:
            transcription_note = f"{subtitle_warning} {asr_note}" if subtitle_warning else asr_note

    effective_mode = "timestamps" if timestamps else ("smart" if (budget > 0 or mode == "smart") else mode)

    # Single fast low-res RGB stream sample for smart budgeting, clean-shot sharpness, motion, color, & movie barcode
    need_stream_sample = (
        not no_frames
        and not timestamps
        and (telemetry_enabled or effective_mode == "smart" or (effective_mode == "scene" and shot_frame != "cut"))
    )
    sample_timestamps = np.empty(0, dtype=np.float64)
    sample_frames = np.empty((0, 0, 0, 3), dtype=np.uint8)
    if need_stream_sample and eff_width and eff_height:
        sample_timestamps, sample_frames = sample_video_stream(
            ffmpeg,
            video_path,
            int(eff_width),
            int(eff_height),
            float(probe.get("duration") or 0.0),
            local_start=local_start,
            local_end=local_end,
            abs_origin=abs_origin,
            crop_filter=crop_filter,
            ffmpeg_threads=ffmpeg_threads,
        )

    frames: list[dict] = []
    if not no_frames:
        if timestamps:
            frames = extract_timestamps(
                ffmpeg,
                video_path,
                run_dir / "frames",
                timestamps,
                width=width,
                crop_filter=crop_filter,
                ffmpeg_threads=ffmpeg_threads,
                local_offset=local_offset,
            )
        elif effective_mode == "smart":
            frames = extract_smart_budget_frames(
                ffmpeg,
                video_path,
                run_dir / "frames",
                duration=float(probe.get("duration") or 0.0),
                budget=budget,
                width=width,
                local_start=local_start,
                local_end=local_end,
                abs_origin=abs_origin,
                local_offset=local_offset,
                sample_timestamps=sample_timestamps,
                sample_frames=sample_frames,
                chapters=chapters,
                heatmap_peaks=heatmap_peaks,
                sponsor_segments=sponsorblock_segments,
                crop_filter=crop_filter,
                ffmpeg_threads=ffmpeg_threads,
            )
        elif mode == "scene" and (shot_frame != "cut" or telemetry_enabled) and not dedup:
            frames = extract_clean_scene_frames(
                ffmpeg,
                video_path,
                run_dir / "frames",
                duration=float(probe.get("duration") or 0.0),
                scene_threshold=scene_threshold,
                max_frames=max_frames,
                width=width,
                shot_frame=shot_frame,
                local_start=local_start,
                local_end=local_end,
                abs_origin=abs_origin,
                local_offset=local_offset,
                sample_timestamps=sample_timestamps,
                sample_frames=sample_frames,
                crop_filter=crop_filter,
                ffmpeg_threads=ffmpeg_threads,
            )
        else:
            frames = extract_frames(
                ffmpeg,
                video_path,
                run_dir / "frames",
                mode,
                probe.get("video_codec"),
                local_start,
                local_end,
                fps,
                scene_threshold,
                max_frames,
                width,
                dedup=dedup,
                crop_filter=crop_filter,
                ffmpeg_threads=ffmpeg_threads,
                abs_origin=abs_origin,
            )

    ocr_result = run_ocr_on_frames(frames, backend=ocr) if (ocr != "off" and frames) else None

    # Creative Telemetry: Color palette + grade + movie_barcode.jpg + audio energy/BPM/beat-sync
    color_analysis: dict | None = None
    movie_barcode_path: Path | None = None
    audio_analysis: dict | None = None

    if telemetry_enabled and sample_frames.size > 0:
        global_palette = extract_palette_from_rgb(sample_frames, n_colors=6)
        grade_tokens = compute_grade_tokens(sample_frames)
        movie_barcode_path = render_movie_barcode(
            sample_frames,
            global_palette,
            span_duration,
            run_dir / "movie_barcode.jpg",
            abs_origin=abs_origin,
        )
        color_analysis = {
            "palette": global_palette,
            "grade": grade_tokens,
            "movie_barcode": str(movie_barcode_path) if movie_barcode_path else None,
        }

    if telemetry_enabled and probe.get("audio_codec"):
        cut_ts = (
            [float(f.get("shot_start_seconds", f["seconds"])) for f in frames]
            if effective_mode in ("scene", "smart")
            else []
        )
        audio_analysis = analyze_audio_and_beats(
            ffmpeg,
            video_path,
            cut_timestamps=cut_ts,
            local_start=local_start,
            local_end=local_end,
            abs_origin=abs_origin,
            ffmpeg_threads=ffmpeg_threads,
        )

    pacing: dict | None = None
    if effective_mode in ("scene", "smart") and frames:
        pacing = compute_pacing_stats(
            frames,
            orig_duration,
            start=start,
            end=end,
            audio_analysis=audio_analysis,
        )

    contact_sheets: list[dict] = []
    if contact_sheet and frames:
        cols, rows = choose_sheet_grid(eff_width, eff_height, explicit_grid=sheet_grid)
        contact_sheets = build_contact_sheets(
            frames,
            run_dir / "contact_sheets",
            cols=cols,
            rows=rows,
            tile_width=tile_width,
            sheet_format=sheet_format,
            audio_analysis=audio_analysis,
        )

    metadata = {
        "title": resolve_display_title(info, video_path.stem),
        "uploader": info.get("uploader") or info.get("channel"),
        "platform": info.get("extractor_key") or info.get("extractor") or "local",
        "upload_date": info.get("upload_date"),
        "url": info.get("webpage_url") or source,
        "tags": info.get("tags") or [],
        "chapters": chapters,
        "heatmap_peaks": heatmap_peaks,
        "sponsorblock_segments": sponsorblock_segments,
        "comments": top_comments,
        "crop_box": crop_box,
        "description": (info.get("description") or "")[:3000],
        **probe,
        "duration": round(orig_duration, 2),
    }

    markdown_path = write_training_markdown(
        run_dir / "video.md",
        metadata,
        cues,
        frames,
        contact_sheets,
        audio_path,
        effective_mode,
        preset=preset,
        pacing=pacing,
        color_analysis=color_analysis,
        audio_analysis=audio_analysis,
        movie_barcode_path=movie_barcode_path,
        ocr_result=ocr_result,
    )

    audio_summary_compact = (
        {k: v for k, v in audio_analysis.items() if k not in ("cut_matches", "energy_curve")}
        if audio_analysis
        else None
    )
    audio_summary_full = (
        {k: v for k, v in audio_analysis.items() if k != "cut_matches"}
        if audio_analysis
        else None
    )

    telemetry_stdout = (
        {"color": color_analysis, "audio": audio_summary_compact}
        if (color_analysis or audio_summary_compact)
        else None
    )
    telemetry_file = (
        {"color": color_analysis, "audio": audio_summary_full}
        if (color_analysis or audio_summary_full)
        else None
    )

    summary = {
        "ok": True,
        "preset": preset,
        "source": source,
        "run_dir": str(run_dir),
        "markdown_path": str(markdown_path),
        "video_path": str(video_path),
        "video_time_origin": round(local_offset, 3),
        "was_sliced": was_sliced,
        "cache_hit": cache_hit,
        "cached_from": cached_from,
        "clip_path": str(clip_path) if clip_path else None,
        "audio_path": str(audio_path) if audio_path else None,
        "transcript_path": str(transcript_path) if transcript_path else None,
        "transcript_source": transcript_source,
        "transcription_note": transcription_note,
        "frames_dir": str(run_dir / "frames") if frames else None,
        "movie_barcode_path": str(movie_barcode_path) if movie_barcode_path else None,
        "contact_sheets": contact_sheets,
        "extraction_mode": effective_mode,
        "shot_frame": shot_frame if effective_mode == "scene" else None,
        "crop_box": crop_box,
        "dedup": dedup,
        "frame_count": len(frames),
        "chapter_count": len(chapters),
        "pacing": {k: v for k, v in pacing.items() if k != "shots"} if pacing else None,
        "telemetry": telemetry_stdout,
        "ocr": ocr_result,
        "metadata": metadata,
    }

    summary_path = run_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {**summary, "pacing": pacing, "telemetry": telemetry_file, "frames": frames},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with contextlib.suppress(OSError, sqlite3.Error):
        index_run(run_dir, db_path=db_path_resolved)
    return {**summary, "summary_path": str(summary_path)}


def run_batch(sources: list[str], jobs: int = 3, compare: bool = False, **extract_kwargs) -> dict:
    """Process multiple sources concurrently with isolated per-video error handling."""
    workers = max(1, min(jobs, len(sources)))
    cpu_count = os.cpu_count() or 4
    per_job_threads = max(1, math.floor(cpu_count / workers)) if workers > 1 else 0
    extract_kwargs["ffmpeg_threads"] = per_job_threads

    ordered_results: list[dict | None] = [None] * len(sources)

    def worker(idx: int, src: str) -> tuple[int, dict]:
        try:
            return idx, run_extract(source=src, **extract_kwargs)
        except Exception as exc:  # noqa: BLE001
            return idx, {"ok": False, "source": src, "error": str(exc)}

    if workers == 1:
        for i, src in enumerate(sources):
            _, res = worker(i, src)
            ordered_results[i] = res
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(worker, i, src) for i, src in enumerate(sources)]
            for fut in as_completed(futures):
                idx, res = fut.result()
                ordered_results[idx] = res

    results = [r for r in ordered_results if r is not None]
    ok_runs = [r for r in results if r.get("ok")]
    ok_count = len(ok_runs)

    comparison: dict | None = None
    if compare and ok_count >= 2:
        out_base = Path(str(extract_kwargs.get("out_dir") or "./unspool-runs")).expanduser().resolve()
        comparison = compare_runs(
            [Path(r["run_dir"]) for r in ok_runs],
            out_markdown=out_base / "comparison.md",
            board_path=out_base / "comparison_board.jpg",
        )

    payload: dict = {
        "batch": True,
        "total": len(results),
        "ok_count": ok_count,
        "error_count": len(results) - ok_count,
        "jobs": workers,
        "results": results,
    }
    if comparison is not None:
        payload["comparison"] = comparison
    return payload


__all__ = [
    "UnspoolError",
    "align_spoken_text",
    "analyze_audio_and_beats",
    "build_contact_sheets",
    "canonical_source_key",
    "check_dependencies",
    "choose_sheet_grid",
    "clean_runs",
    "compare_runs",
    "compute_grade_tokens",
    "compute_pacing_stats",
    "default_smart_budget",
    "detect_crop_box",
    "detect_ocr_backends",
    "detect_transcribers",
    "download_media",
    "download_video",
    "ensure_path",
    "expand_playlist",
    "extract_audio",
    "extract_carousel_items",
    "extract_chapters",
    "extract_clean_scene_frames",
    "extract_frames",
    "extract_heatmap_peaks",
    "extract_palette_from_rgb",
    "extract_smart_budget_frames",
    "extract_sponsorblock_segments",
    "extract_timestamps",
    "extract_top_comments",
    "format_bytes",
    "format_time",
    "get_version",
    "index_directory",
    "index_run",
    "inspect_video",
    "install_hints",
    "is_safe_public_url",
    "is_url",
    "list_library",
    "lookup_cached_media",
    "make_run_dir",
    "materialize_cached_media",
    "parse_frame_rate",
    "parse_subtitle_cues",
    "parse_time",
    "parse_vtt_cues",
    "probe_video",
    "render_movie_barcode",
    "require_binary",
    "resolve_display_title",
    "run_batch",
    "run_cmd",
    "run_extract",
    "run_ocr_on_frames",
    "run_zoom",
    "sample_video_stream",
    "search_library",
    "select_best_subtitle",
    "select_budgeted_shots",
    "transcribe_audio_local",
    "trim_clip",
    "write_training_markdown",
    "write_transcript",
    "yaml_escape",
]
