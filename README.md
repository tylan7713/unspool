# `unspool`

Unspool YouTube, Instagram, and local videos (single or parallel batches) into frame-by-frame visuals, scene pacing metrics, contact sheets, deduplicated transcripts, audio, and clean Markdown for AI agents—whether you're learning from **tutorials** or pulling reusable elements from **reference videos**. Zero Python dependencies—just `yt-dlp` and `ffmpeg`.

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

### Reference / Inspiration Videos (Pulling Good Elements)
```bash
# Auto-uses --mode scene --contact-sheet + computes shot durations & cuts/min
unspool "https://www.instagram.com/reel/..." --preset reference

# Batch multiple reference videos in parallel
unspool "<url1>" "<url2>" "<url3>" --jobs 3 --preset reference

# Zoom in frame-by-frame on one standout 3-second transition or text animation
unspool "<run_dir>/video.mp4" --mode all --start 0:04 --end 0:07 --width 0
```

### Tutorial Videos
```bash
# Ultra-fast keyframe extraction + 4x4 contact sheets (best first pass)
unspool "https://www.youtube.com/watch?v=..." --mode keyframes --contact-sheet

# Fixed frame rate at 1 fps (defaults to fast 720p short-edge H.264; --max-height 0 for 4K)
unspool "https://www.youtube.com/watch?v=..." --mode fps --fps 1 --contact-sheet

# True frame-by-frame (every decoded frame)
unspool "https://www.instagram.com/reel/..." --mode all

# Login-gated Instagram or YouTube video via browser cookies
unspool "https://www.instagram.com/reel/..." --mode all --cookies-from-browser chrome

# Batch from a file or YouTube playlist in parallel
unspool --from-file links.txt --jobs 4 --mode fps --fps 1 --contact-sheet
unspool "https://www.youtube.com/playlist?list=..." --playlist --jobs 3 --mode keyframes
```

## Built-In Speed & Craft Features
- **Reference Mode (`--preset reference`):** Detects every scene cut, generates contact sheets, and auto-calculates exact **shot durations, average/median shot length, and cuts-per-minute** in `video.md` and `summary.json`.
- **Smart short-edge resolution (`--max-height 720`):** Uses `yt-dlp`'s `res:720` (`1280×720` landscape or `720×1280` vertical Reels/Shorts) + prefers fast-decoding H.264 (`--max-height 0` keeps full 4K).
- **Parallel fragment downloads (`--concurrent-fragments 8`)** + **parallel batch execution (`--jobs N`)** with per-video fault isolation.
- **Ultra-fast `--mode keyframes`** (`-skip_frame nokey`), **macOS VideoToolbox** acceleration on `all`/`fps`, and **scale-before-scene** in `--mode scene`.
- **Tiled `--contact-sheet` grids** (`4x4` default) so AI agents skim full edits in a few image reads.

## Outputs

Each run writes to `./unspool-runs/<timestamp>_<slug>/` (override with `--out-dir`):
- `video.md` — clean Markdown scaffold with YAML frontmatter, metadata, auto-measured pacing table (in `scene`/`reference` mode), deduplicated transcript, contact sheets, and frame-by-frame timeline
- `frames/frame_00001.jpg ...` — extracted JPEG frames with exact `ffmpeg` PTS timestamps
- `contact_sheets/sheet_001.jpg ...` — tiled `4x4` overview sheets
- `video.mp4` (plus `clip.mp4` when `--save-clip` is passed with `--start`/`--end`)
- `transcript.txt` — cleaned timestamped captions (when available)
- `audio.mp3` — 16 kHz mono audio (auto-extracted when captions are missing, or with `--audio`)
- `summary.json` — machine-readable JSON manifest including full `pacing` metrics and frame timestamps
