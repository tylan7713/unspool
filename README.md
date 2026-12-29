# `unspool`

Unspool YouTube, Instagram, and local videos (single or parallel batches) into frame-by-frame visuals, contact sheets, deduplicated transcripts, audio, and clean Markdown for AI agents and training. Zero Python dependencies—just `yt-dlp` and `ffmpeg`.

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

**Windows prerequisites:**
```powershell
winget install yt-dlp.yt-dlp
winget install Gyan.FFmpeg
```

## Usage

### Single Video
```bash
# Ultra-fast keyframe extraction + 4x4 contact sheets (best first pass)
unspool "https://www.youtube.com/watch?v=..." --mode keyframes --contact-sheet

# True frame-by-frame (every single frame — great for Reels/Shorts or slices)
unspool "https://www.instagram.com/reel/..." --mode all

# Login-gated Instagram or YouTube video via browser cookies
unspool "https://www.instagram.com/reel/..." --mode all --cookies-from-browser chrome

# Fixed frame rate at 1 fps (defaults to fast 720p H.264; pass --max-height 0 for 4K)
unspool "https://www.youtube.com/watch?v=..." --mode fps --fps 1 --contact-sheet

# Every visual cut / slide transition
unspool "https://www.youtube.com/watch?v=..." --mode scene --scene-threshold 0.25

# Focused time slice at full original resolution
unspool "https://www.youtube.com/watch?v=..." --mode all --start 0:10 --end 0:25 --max-height 0 --width 0
```

### Multiple Videos in Parallel
```bash
# Pass multiple URLs or files at once
unspool "<url1>" "<url2>" "<url3>" --jobs 3 --mode keyframes --contact-sheet

# Read URLs from a text file (one per line; # comments allowed)
unspool --from-file links.txt --jobs 4 --mode fps --fps 1

# Expand a YouTube playlist and process videos in parallel
unspool "https://www.youtube.com/playlist?list=..." --playlist --jobs 3 --mode keyframes
```

## Speed Features (Built-In)
- **Fast H.264 + `720p` default (`--max-height 720`):** Avoids downloading & software-decoding 4K AV1 when scaling to `1024px` frames (`--max-height 0` keeps full 4K).
- **Parallel fragment downloads (`--concurrent-fragments 8`):** Streams HLS/DASH fragments concurrently in `yt-dlp`.
- **Ultra-fast `--mode keyframes`:** Uses `-skip_frame nokey` to skip decoding P/B-frames entirely.
- **macOS VideoToolbox acceleration:** Automatically accelerates full-stream H.264/HEVC decoding in `all` / `fps` modes with safe CPU fallback.
- **Scale-before-scene:** Scales frames before running `gt(scene)` in `--mode scene`.
- **Parallel batch execution (`--jobs N`):** Runs multiple downloads and extractions concurrently with per-video fault isolation.
- **Tiled `--contact-sheet` grids:** Lets AI agents skim long videos in a handful of image reads before zooming into full-res frames.

## Outputs

Each run writes to `./unspool-runs/<timestamp>_<slug>/` (override with `--out-dir`):
- `video.md` — clean Markdown scaffold with YAML frontmatter, metadata, deduplicated transcript, contact sheets (when enabled), and frame-by-frame timeline aligned with speech
- `frames/frame_00001.jpg ...` — extracted JPEG frames with exact `ffmpeg` PTS timestamps
- `contact_sheets/sheet_001.jpg ...` — tiled `4x4` overview sheets (when `--contact-sheet` is passed)
- `video.mp4` (plus `clip.mp4` when `--save-clip` is passed with `--start`/`--end`)
- `transcript.txt` — cleaned timestamped captions (when available)
- `audio.mp3` — 16 kHz mono audio (auto-extracted when captions are missing, or with `--audio`)
- `summary.json` — machine-readable JSON manifest of all outputs and frame timestamps
