# `unspool`

Unspool YouTube, Instagram, and local videos into frame-by-frame visuals, deduplicated transcripts, audio, and clean Markdown for AI agents and training. Zero Python dependencies—just `yt-dlp` and `ffmpeg`.

## One-Command Install (macOS / Linux)

```bash
curl -fsSL https://raw.githubusercontent.com/tylan7713/unspool/main/install.sh | bash
```

This single command automatically:
1. Installs `yt-dlp` and `ffmpeg` via Homebrew if missing (on macOS)
2. Installs the `unspool` CLI cleanly (`uv`, `pipx`, or an isolated venv—never trips macOS PEP 668)
3. Runs `unspool init-agent` so local AI agents (Antigravity, Claude Code, Codex, Cursor, Gemini CLI, etc.) auto-discover it
4. Runs `unspool doctor` to confirm everything works

### Alternative Install Methods

**Direct from GitHub with `uv` or `pipx` (macOS, Linux, Windows):**
```bash
uv tool install git+https://github.com/tylan7713/unspool.git && unspool init-agent
# or: pipx install git+https://github.com/tylan7713/unspool.git && unspool init-agent
```

**From a local folder / ZIP:**
```bash
cd unspool
./install.sh
```

**Windows prerequisites:**
```powershell
winget install yt-dlp.yt-dlp
winget install Gyan.FFmpeg
```

## Usage

```bash
# Check dependencies
unspool doctor

# True frame-by-frame (every single frame — great for Reels/Shorts or slices)
unspool "https://www.instagram.com/reel/..." --mode all

# Login-gated Instagram or YouTube video via browser cookies
unspool "https://www.instagram.com/reel/..." --mode all --cookies-from-browser chrome

# YouTube video at 1 fps (uncapped)
unspool "https://www.youtube.com/watch?v=..." --mode fps --fps 1

# Every visual cut / slide transition
unspool "https://www.youtube.com/watch?v=..." --mode scene --scene-threshold 0.25

# Focused time slice at native resolution (add --save-clip to also save clip.mp4)
unspool "https://www.youtube.com/watch?v=..." --mode all --start 0:10 --end 0:25 --width 0

# Print a copy-pasteable instruction block for any AI agent
unspool prompt
```

## Outputs

Each run writes to `./unspool-runs/<timestamp>_<slug>/` (override with `--out-dir`):
- `video.md` — clean Markdown scaffold with YAML frontmatter, metadata, deduplicated transcript, and frame-by-frame timeline aligned with speech
- `frames/frame_00001.jpg ...` — extracted JPEG frames with exact `ffmpeg` PTS timestamps
- `video.mp4` (plus `clip.mp4` when `--save-clip` is passed with `--start`/`--end`)
- `transcript.txt` — cleaned timestamped captions (when available)
- `audio.mp3` — 16 kHz mono audio (auto-extracted when captions are missing, or with `--audio`)
- `summary.json` — machine-readable JSON manifest of all outputs and frame timestamps
