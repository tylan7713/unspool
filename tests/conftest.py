"""Shared synthetic-video pytest fixtures (zero network, deterministic via ffmpeg lavfi)."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest


def _require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        pytest.skip("ffmpeg is required for integration tests")
    return path


def _write_click_track_wav(wav_path: Path, duration_s: float = 8.0, bpm: float = 120.0, sr: int = 16000) -> Path:
    """Generate a crisp percussive click track at exact BPM (clicks at 0.0, 0.5, 1.0, ... for 120 BPM)."""
    n_samples = int(round(duration_s * sr))
    audio = np.zeros(n_samples, dtype=np.float32)
    period = 60.0 / bpm
    click_dur = 0.035
    click_len = int(round(click_dur * sr))
    t_click = np.arange(click_len, dtype=np.float32) / sr
    # Percussive sharp-attack decaying multi-harmonic burst (strong broadband spectral flux)
    env = np.exp(-t_click * 95.0)
    click = env * (
        0.55 * np.sin(2.0 * np.pi * 1000.0 * t_click)
        + 0.30 * np.sin(2.0 * np.pi * 2400.0 * t_click)
        + 0.15 * np.sin(2.0 * np.pi * 4200.0 * t_click)
    )

    t = 0.0
    while t < duration_s - 0.05:
        idx = int(round(t * sr))
        end = min(n_samples, idx + click_len)
        audio[idx:end] += click[: end - idx]
        t += period

    pcm16 = np.clip(audio * 28000.0, -32767, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return wav_path


@pytest.fixture(scope="session")
def synthetic_reference_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """8-second 4-shot 16:9 MP4 with distinct vivid colors, sharp edges, motion, and exact 120 BPM beats."""
    ffmpeg = _require_ffmpeg()
    work = tmp_path_factory.mktemp("synth_ref")
    wav = _write_click_track_wav(work / "beats_120bpm.wav", duration_s=8.0, bpm=120.0)
    out = work / "reference_4shots_120bpm.mp4"

    # 4 distinct 2-second shots with cuts at exact 2.0s, 4.0s, 6.0s (dead on 120 BPM beats!):
    # Shot 1 (0-2s): Crimson Red + static grid
    # Shot 2 (2-4s): Cobalt Blue + panning white bar (real continuous motion!)
    # Shot 3 (4-6s): Emerald Green + static grid
    # Shot 4 (6-8s): Golden Amber + diagonal scrolling pattern (fast motion!)
    fc = (
        "color=c=#D92626:s=640x360:d=2:r=25,drawgrid=w=40:h=40:t=2:c=white@0.8[v0];"
        "color=c=#1E4FD9:s=640x360:d=2:r=25,drawbox=x=40:y=60:w=140:h=240:color=white:t=fill,scroll=horizontal=0.04[v1];"
        "color=c=#1FB85C:s=640x360:d=2:r=25,drawgrid=w=32:h=32:t=2:c=black@0.7[v2];"
        "color=c=#E5A11A:s=640x360:d=2:r=25,drawbox=x=60:y=60:w=160:h=160:color=black:t=fill,scroll=horizontal=0.06:vertical=0.04[v3];"
        "[v0][v1][v2][v3]concat=n=4:v=1:a=0[vout]"
    )
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(wav),
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "0:a",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k",
        "-shortest",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    return out


@pytest.fixture(scope="session")
def synthetic_vertical_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """4-second 9:16 vertical Reel-aspect video with 2 distinct shots and sidecar .srt."""
    ffmpeg = _require_ffmpeg()
    work = tmp_path_factory.mktemp("synth_vert")
    out = work / "reel_vertical.mp4"

    fc = (
        "color=c=#7C3AED:s=360x640:d=2:r=25,drawgrid=w=40:h=40:t=2:c=white@0.8[v0];"
        "color=c=#06B6D4:s=360x640:d=2:r=25,drawbox=x=40:y=80:w=280:h=140:color=white:t=fill,scroll=vertical=0.05[v1];"
        "[v0][v1]concat=n=2:v=1:a=0[vout]"
    )
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "0:a",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-shortest",
        str(out),
    ]
    subprocess.run(cmd, check=True)

    srt = work / "reel_vertical.srt"
    srt.write_text(
        "1\n00:00:00,200 --> 00:00:01,800\nPurple vertical opener.\n\n"
        "2\n00:00:02,100 --> 00:00:03,800\nCyan motion second shot.\n",
        encoding="utf-8",
    )
    return out
