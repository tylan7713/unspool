# `unspool`

Unspool YouTube, Instagram, and local videos (single or parallel batches) into frame-by-frame visuals, timestamp-stamped contact sheets, scene pacing metrics, YouTube chapters, deduplicated transcripts, audio, and clean Markdown for AI agents—whether you're learning from **tutorials** or pulling reusable elements from **reference videos**. Zero Python dependencies—just `yt-dlp` and `ffmpeg`.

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

**From PyPI with `uv`, `pipx`, or `pip` (macOS, Linux, Windows):**
```bash
uv tool install unspool-cli && unspool init-agent
# or: pipx install unspool-cli && unspool init-agent
# or: pip install unspool-cli && unspool init-agent
```

**Direct from GitHub:**
```bash
uv tool install git+https://github.com/tylan7713/unspool.git && unspool init-agent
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

# Fast-seek exact timestamps spotted on a stamped contact sheet (<1s, full res)
unspool "<run_dir>/video.mp4" --timestamps 0:12,0:34.5,1:08 --width 0

# Or pull every single frame of a standout 3-second transition/animation
unspool "<run_dir>/video.mp4" --mode all --start 0:04 --end 0:07 --width 0
```

### Tutorial Videos
```bash
# 1 fps with near-duplicate frame removal + timestamped 4x4 contact sheets
unspool "https://www.youtube.com/watch?v=..." --mode fps --fps 1 --dedup --contact-sheet

# Ultra-fast keyframe overview + contact sheets
unspool "https://www.youtube.com/watch?v=..." --mode keyframes --contact-sheet

# True frame-by-frame (every decoded frame)
unspool "https://www.instagram.com/reel/..." --mode all

# Auto-transcribe uncaptioned videos using an installed local Whisper binary
unspool "https://www.instagram.com/reel/..." --mode fps --fps 1 --transcribe

# Login-gated Instagram or YouTube video via browser cookies
unspool "https://www.instagram.com/reel/..." --mode all --cookies-from-browser chrome

# Batch from a file or YouTube playlist in parallel
unspool --from-file links.txt --jobs 4 --mode fps --fps 1 --dedup --contact-sheet
unspool "https://www.youtube.com/playlist?list=..." --playlist --jobs 3 --mode keyframes
```

### Clean Up & Update
```bash
# Delete raw .mp4, audio.mp3, frames/, and contact_sheets/ while keeping
# training.md, reference.md, and hero_frames/ intact
unspool clean "<run_dir>"
unspool clean --all --out-dir ./unspool-runs
unspool clean --all --dry-run

# Check for or install the latest release (also refreshes AI agent skills)
unspool update --check
unspool update
```

*(Set `UNSPOOL_NO_UPDATE_CHECK=1` to silence the once-a-day stderr update notice.)*

## Built-In Features
- **Timestamped Contact Sheets (`--contact-sheet`):** Pure-stdlib `#NNNN MM:SS` badges stamped directly onto every tile (works on every `ffmpeg` build, even without `drawtext`).
- **Exact-Timestamp Zoom (`--timestamps`):** Fast-seek individual full-resolution frames in `<1s`.
- **Near-Duplicate Deduplication (`--dedup`):** Drops static duplicate frames via `ffmpeg mpdecimate` while keeping exact source timestamps.
- **Reference Mode (`--preset reference`):** Auto-detects scene cuts, builds stamped contact sheets, and calculates exact shot durations, median/avg shot length, and cuts-per-minute.
- **YouTube Chapters:** Automatically extracted from `yt-dlp` metadata into `video.md` and `summary.json`.
- **Optional Local Whisper (`--transcribe`):** Auto-detects `mlx_whisper`, `whisper`, or `whisper-cli` when captions are missing (zero required dependencies).
- **Safe Cleanup (`unspool clean`):** Wipes heavy raw media while always protecting `training.md`, `reference.md`, and `hero_frames/`.
- **Fast Downloads & Parallelism:** Short-edge `720p` H.264 default (`1280×720` landscape / `720×1280` vertical Reels), `-N 8` parallel fragments, VideoToolbox hardware decode, and `--jobs N` parallel batching.
