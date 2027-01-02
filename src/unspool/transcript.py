"""Subtitle selection (manual > auto, local sidecar .srt/.vtt), parsing, and local ASR."""

from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
from pathlib import Path

from .doctor import detect_transcribers
from .media import format_time, parse_time

TIME_RANGE_RE = re.compile(
    r"^((?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})\s+-->\s+((?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3})"
)
TAG_RE = re.compile(r"<[^>]+>")


def _strip_rolling_overlap(prev: str, curr: str) -> str:
    """Remove progressive rolling-caption prefix duplication from YouTube VTT cues."""
    if not prev or not curr:
        return curr
    if curr == prev or prev.endswith(curr):
        return ""
    if curr.startswith(prev):
        return curr[len(prev):].strip()
    prev_words = prev.split()
    curr_words = curr.split()
    max_k = min(len(prev_words), len(curr_words))
    for k in range(max_k, 1, -1):
        if prev_words[-k:] == curr_words[:k]:
            return " ".join(curr_words[k:]).strip()
    return curr


def parse_subtitle_cues(sub_path: Path) -> list[dict]:
    """Parse WebVTT (.vtt) or SubRip (.srt) cues with rolling-caption deduplication."""
    cues: list[dict] = []
    cur_start: float | None = None
    cur_end: float | None = None
    cur_lines: list[str] = []
    prev_raw = ""

    def flush() -> None:
        nonlocal cur_start, cur_end, cur_lines, prev_raw
        start_val, end_val = cur_start, cur_end
        cur_start = None
        cur_end = None
        if start_val is None or not cur_lines:
            cur_lines = []
            return
        raw_text = re.sub(r"\s+", " ", " ".join(cur_lines)).strip()
        cur_lines = []
        if not raw_text:
            return
        delta = _strip_rolling_overlap(prev_raw, raw_text)
        prev_raw = raw_text
        if not delta:
            if cues:
                cues[-1]["end"] = max(cues[-1]["end"], end_val or start_val)
            return
        cues.append({"start": start_val, "end": end_val or start_val, "text": delta})

    for raw in sub_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip().lstrip("\ufeff")
        if not line:
            flush()
            continue
        if line.startswith(("WEBVTT", "Kind:", "Language:", "NOTE", "STYLE")):
            continue
        m = TIME_RANGE_RE.match(line)
        if m:
            flush()
            cur_start = parse_time(m.group(1).replace(",", "."))
            cur_end = parse_time(m.group(2).replace(",", "."))
            continue
        if line.isdigit() and cur_start is None:
            continue
        cleaned = html.unescape(TAG_RE.sub("", line)).strip()
        if cleaned:
            cur_lines.append(cleaned)
    flush()
    return cues


# Backwards-compatible alias
parse_vtt_cues = parse_subtitle_cues


def select_best_subtitle(
    run_dir: Path,
    video_path: Path | None = None,
    info: dict | None = None,
) -> tuple[Path | None, str | None]:
    """Choose the highest-quality subtitle file, preferring manual captions over auto-subs.

    Also checks local sidecar `.vtt` / `.srt` files next to local video files.
    Returns `(path, caption_kind)` where `caption_kind` is `'manual'`, `'auto'`, or `'sidecar'`.
    """
    downloaded = sorted(p for p in run_dir.iterdir() if p.is_file() and p.suffix.lower() in (".vtt", ".srt"))
    if downloaded:
        manual_langs = set((info or {}).get("subtitles") or {})
        auto_langs = set((info or {}).get("automatic_captions") or {})

        def rank(path: Path) -> tuple[int, int, str]:
            # File names look like video.en.vtt or video.en-orig.vtt
            parts = path.stem.split(".")
            lang_tag = parts[-1] if len(parts) > 1 else ""
            is_manual = lang_tag in manual_langs
            is_auto_only = (lang_tag in auto_langs) and not is_manual
            # Prefer manual > unknown > auto-only; prefer shorter/primary lang tags (e.g. 'en' over 'en-orig')
            tier = 0 if is_manual else (2 if is_auto_only else 1)
            return (tier, len(lang_tag), path.name)

        best = min(downloaded, key=rank)
        parts = best.stem.split(".")
        lang_tag = parts[-1] if len(parts) > 1 else ""
        if lang_tag in manual_langs:
            kind = "manual"
        elif lang_tag in auto_langs:
            kind = "auto"
        else:
            kind = "captions"
        return best, kind

    # Check sidecar subtitle files next to a local video file
    if video_path is not None and video_path.parent != run_dir:
        stem = video_path.stem
        for ext in (".vtt", ".srt"):
            exact = video_path.with_suffix(ext)
            if exact.is_file():
                return exact, "sidecar"
            for cand in sorted(video_path.parent.glob(f"{stem}.*{ext}")):
                if cand.is_file():
                    return cand, "sidecar"

    return None, None


def write_transcript(cues: list[dict], out_path: Path, start: float | None, end: float | None) -> list[dict]:
    filtered = [
        c
        for c in cues
        if (start is None or c["end"] >= start) and (end is None or c["start"] <= end)
    ]
    lines = [f"[{format_time(c['start'], include_ms=False)}] {c['text']}" for c in filtered]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return filtered


def align_spoken_text(frames: list[dict], cues: list[dict]) -> list[str]:
    if not cues or not frames:
        return ["" for _ in frames]
    aligned: list[str] = []
    for idx, frame in enumerate(frames):
        window_start = frame.get("shot_start_seconds", frame["seconds"])
        if idx + 1 < len(frames):
            window_end = frames[idx + 1].get("shot_start_seconds", frames[idx + 1]["seconds"])
        else:
            window_end = frame.get("shot_end_seconds", window_start + 5.0)
        parts = [
            c["text"]
            for c in cues
            if c["start"] < window_end and c["end"] >= window_start
        ]
        seen: set[str] = set()
        unique_parts: list[str] = []
        for p in parts:
            if p not in seen:
                seen.add(p)
                unique_parts.append(p)
        aligned.append(" ".join(unique_parts))
    return aligned


def _find_whisper_cpp_model() -> Path | None:
    env_model = os.environ.get("UNSPOOL_WHISPER_MODEL")
    if env_model:
        p = Path(env_model).expanduser().resolve()
        if p.is_file():
            return p
    search_dirs = [
        Path.home() / ".cache" / "whisper-cpp",
        Path.home() / ".cache" / "whisper",
        Path.home() / ".local" / "share" / "whisper-cpp",
        Path("/opt/homebrew/share/whisper-cpp"),
        Path("/usr/local/share/whisper-cpp"),
    ]
    for directory in search_dirs:
        if directory.is_dir():
            matches = sorted(directory.glob("ggml-*.bin"))
            if matches:
                return matches[0]
    return None


def transcribe_audio_local(
    audio_path: Path,
    run_dir: Path,
    backend: str = "auto",
) -> tuple[Path | None, str | None, str | None]:
    """Run an installed local ASR binary if available. Returns (vtt_path, used_backend, note)."""
    available = detect_transcribers()
    if backend == "off":
        return None, None, None
    if backend == "auto":
        if not available:
            return (
                None,
                None,
                "No local Whisper/ASR binary found (checked mlx_whisper, parakeet-mlx, whisper, whisper-cli, whisper-cpp). "
                "Install one (e.g. `brew install whisper-cpp` or `uv tool install mlx-whisper`) or inspect audio.mp3 directly.",
            )
        chosen = next(iter(available))
    else:
        if backend not in available:
            return None, None, f"Requested local transcriber '{backend}' was not found on PATH."
        chosen = backend

    exe = available[chosen]
    out_dir = run_dir / "_asr"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        if chosen == "mlx_whisper":
            cmd = [exe, str(audio_path), "--output-dir", str(out_dir), "--output-format", "vtt"]
        elif chosen == "parakeet-mlx":
            cmd = [exe, str(audio_path), "--output-dir", str(out_dir), "--output-format", "vtt"]
        elif chosen == "whisper":
            cmd = [exe, str(audio_path), "--output_dir", str(out_dir), "--output_format", "vtt", "--model", "base"]
        else:
            model_path = _find_whisper_cpp_model()
            if model_path is None:
                return (
                    None,
                    chosen,
                    f"{chosen} is installed, but no ggml-*.bin model was found. "
                    "Set UNSPOOL_WHISPER_MODEL=/path/to/ggml-base.en.bin (or place it in ~/.cache/whisper-cpp/).",
                )
            prefix = out_dir / "transcript"
            cmd = [exe, "-m", str(model_path), "-f", str(audio_path), "-ovtt", "-of", str(prefix)]

        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            tail = err[-1] if err else f"exit {proc.returncode}"
            return None, chosen, f"Local transcription with {chosen} failed: {tail}"
        vtts = sorted(out_dir.glob("*.vtt")) + sorted(out_dir.glob("*.srt"))
        if not vtts:
            return None, chosen, f"{chosen} finished without producing a .vtt/.srt file."
        dest = run_dir / f"whisper{vtts[0].suffix}"
        shutil.move(str(vtts[0]), str(dest))
        return dest, chosen, None
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
