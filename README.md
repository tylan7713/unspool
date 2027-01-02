# `unspool`

Agent-native video eye: unspool YouTube, Instagram, and local videos (single or parallel batches) into **clean-shot visuals**, **creative telemetry** (HEX color palettes, `movie_barcode.jpg`, estimated BPM & cut-to-beat alignment %, per-shot motion intensity), **aspect-aware waveform contact sheets**, on-demand **`unspool zoom` frames & looping WebP/GIF/MP4 motion clips**, deduplicated transcripts, audio, and clean Markdown for AI agents—whether you're learning from **tutorials** or dissecting **reference videos**.

## One-Command Install (macOS / Linux)

```bash
curl -fsSL https://raw.githubusercontent.com/tylan7713/unspool/main/install.sh | bash
```

This single command automatically:
1. Installs `yt-dlp` and `ffmpeg` via Homebrew if missing (on macOS)
2. Installs the `unspool` CLI cleanly (`uv`, `pipx`, or an isolated venv—never trips macOS PEP 668)
3. Runs `unspool init-agent` so local AI agents (Antigravity, Claude Code, Codex, Cursor, Gemini CLI, Windsurf, OpenCode, Copilot) auto-discover it
4. Runs `unspool doctor` to verify `yt-dlp`, `ffmpeg`, JS runtimes (`deno`), and optional local ASR binaries

### Alternative Install Methods

**From PyPI with `uv`, `pipx`, or `pip` (macOS, Linux, Windows — Python 3.11+):**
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

### Native MCP Server (`unspool mcp` — Live Video Eye for AI Agents)
Connect `unspool` directly to **Claude Code**, **Claude Desktop**, **Cursor**, or **Antigravity** over Model Context Protocol (`stdio`). Every visual tool returns **both** live MCP `ImageContent` (contact sheets, `movie_barcode.jpg`, zoomed full-res frames) **and** structured JSON telemetry:

```bash
# Print ready-to-use MCP setup commands & JSON config for Claude / Cursor / Antigravity
unspool init-agent --mcp
unspool init-agent --mcp-json --mcp-out-dir ~/unspool-runs

# Or start the stdio MCP server directly (all operations confined to --out-dir)
unspool mcp --out-dir ./unspool-runs
```

Exposed MCP tools: `inspect_video`, `unspool_video` (with `budget=N`, `ocr`, `autocrop`, `use_cache`), `get_contact_sheet`, `zoom_video`, `extract_clip`, `get_telemetry`, `compare_runs`, `list_runs`, `search_library`, and `clean_run`.

### Reference / Inspiration Videos (Creative Telemetry & Craft Specs)
```bash
# Instant zero-download preview (duration, chapters, YouTube heatmap peaks, captions)
unspool inspect "https://www.youtube.com/watch?v=..."

# Clean-shot scene extraction + HEX color palettes + movie_barcode.jpg + BPM & cut-on-beat %
# + per-shot motion intensity + aspect-aware contact sheets with bottom audio waveform strip
unspool "https://www.instagram.com/reel/..." --preset reference

# Batch multiple reference videos in parallel + auto-build comparison.md & comparison_board.jpg
unspool "<url1>" "<url2>" "<url3>" --jobs 3 --preset reference --compare

# Compare any existing runs side by side (hook length, cuts/min, BPM, beat-sync %, shared HEX colors)
unspool compare --all --out-dir ./unspool-runs --preset reference

# Adaptive token-budget sampling: fit ANY length video into 24 high-information frames
unspool "https://www.youtube.com/watch?v=..." --budget 24 --contact-sheet

# Zoom into exact moments or shots inside an existing run (no orphan directories!)
unspool zoom "<run_dir>" --timestamps 0:12,0:34.5,1:08
unspool zoom "<run_dir>" --shots 2,5,8

# Pull dense frames or export a looping WebP/GIF/MP4 motion clip of a standout transition
unspool zoom "<run_dir>" --range 0:04-0:07 --fps 15
unspool zoom "<run_dir>" --range 0:04-0:07 --clip webp --hero
unspool zoom "<run_dir>" --shot 4 --clip mp4 --hero
```

### Tutorial Videos
```bash
# Tutorial powerup: adaptive 24-frame budget + local OCR (code/slides/URLs) + SponsorBlock + pinned comments
unspool "https://www.youtube.com/watch?v=..." --budget 24 --ocr --skip-sponsors --comments 15 --contact-sheet

# Auto-crop black letterbox/pillarbox bars from cinema clips or screen recordings
unspool "https://www.youtube.com/watch?v=..." --preset reference --autocrop

# Multi-slide Instagram Carousel (mixed photos + videos) or local media folder
unspool "https://www.instagram.com/p/..." --carousel --contact-sheet
unspool ./my-storyboard-folder --contact-sheet --ocr

# 1 fps with near-duplicate frame removal + upgraded contact sheets
unspool "https://www.youtube.com/watch?v=..." --mode fps --fps 1 --dedup --contact-sheet

# Slice-download just a 2-minute section of a 2-hour YouTube video
unspool "https://www.youtube.com/watch?v=..." --start 14:00 --end 16:00 --mode fps --fps 1 --contact-sheet

# Ultra-fast keyframe overview + WebP contact sheets
unspool "https://www.youtube.com/watch?v=..." --mode keyframes --contact-sheet --sheet-format webp

# Auto-transcribe uncaptioned videos using an installed local ASR binary
# (supports mlx_whisper, parakeet-mlx, whisper, whisper-cli / whisper-cpp)
unspool "https://www.instagram.com/reel/..." --mode fps --fps 1 --transcribe

# Login-gated Instagram or YouTube video via browser cookies
unspool "https://www.instagram.com/reel/..." --mode all --cookies-from-browser chrome

# Batch from a file or YouTube playlist in parallel
unspool --from-file links.txt --jobs 4 --mode fps --fps 1 --dedup --contact-sheet
unspool "https://www.youtube.com/playlist?list=..." --playlist --jobs 3 --mode keyframes
```

### Searchable Video Library & Smart URL Cache
Every run is automatically indexed into a zero-dependency SQLite FTS5 library (`~/.local/share/unspool/library.db`) — and stays searchable even after `unspool clean` wipes raw media. Re-running the same YouTube/Instagram URL reuses cached `video.mp4` instantaneously (pass `--no-cache` to force redownload):

```bash
# Browse recent runs
unspool list --preset reference --has-notes

# Full-text FTS5 + telemetry + perceptual HEX color search across your entire archive
unspool search "whip pan" --min-cpm 25 --min-bpm 110 --color "#C81D25"

# Index existing directories (including newly written training.md / reference.md) & prune deleted runs
unspool index --all --out-dir ./unspool-runs --prune
```

### Clean Up, Agent Skills & Update
```bash
# Delete raw .mp4, audio.mp3, frames/, zoom/, and contact_sheets/ while protecting
# training.md, reference.md, hero_frames/, hero_clips/, and movie_barcode.jpg
unspool clean "<run_dir>"
unspool clean --all --out-dir ./unspool-runs
unspool clean --all --dry-run

# Manage universal AI agent skill installations
unspool init-agent --list
unspool init-agent --all
unspool init-agent --uninstall

# Check for or install the latest PyPI release (also refreshes AI agent skills)
unspool update --check
unspool update
```

*(Set `UNSPOOL_NO_UPDATE_CHECK=1` to silence the once-a-day stderr update notice.)*

## Built-In Features
- **Clean-Shot Selection (`--shot-frame sharpest|midpoint|cut`):** In `scene` mode, analyzes each shot's interior via Laplacian sharpness variance to pick a crisp settled frame—never a blurry dissolve or black flash boundary.
- **Creative Telemetry (`--preset reference` or `--telemetry`):**
  - **Color & Grade:** Global + per-shot dominant HEX swatches, brightness/contrast/saturation/warmth tokens, and a visual `movie_barcode.jpg`.
  - **Audio & Beat-Sync:** Normalized RMS energy curve, loudness/silence stats, FFT spectral-flux BPM estimation, and **cut-to-beat alignment %**.
  - **Motion Intensity:** Per-shot motion score & classification (`static`, `subtle`, `pan`, `high-motion`).
- **Upgraded Contact Sheets (`--contact-sheet`):** Aspect-aware grids (`5x2` for vertical 9:16 Reels, `4x4` for 16:9), crisp anti-aliased `#NNNN MM:SS` badges, shot duration + motion + `BEAT` indicators, per-tile color swatches, optional WebP output, and a synchronized bottom audio-waveform + cut-marker strip.
- **First-Class `unspool zoom`:** Fast-seek timestamps, `--shots`, dense `--range --fps` transition frames, or looping WebP/GIF/MP4 motion micro-clips directly inside `<run_dir>/zoom/` (or `hero_frames/` / `hero_clips/` with `--hero`).
- **Persistent Video Library & Smart URL Cache (`unspool list` / `search` / `index`):** Zero-dep SQLite FTS5 archive indexing metadata, transcripts, OCR, comments, `training.md`, `reference.md`, pacing/BPM metrics, and perceptual HEX color search — plus instant download caching by canonical `(platform, video_id)`.
- **Tutorial & Platform Powerups (`--ocr`, `--autocrop`, SponsorBlock, Comments, Carousels):** Zero-install macOS Apple Vision OCR (with `tesseract` fallback) extracting on-screen text & URLs, `ffmpeg cropdetect` letterbox auto-cropping, `--skip-sponsors` / `--mark-sponsors`, pinned & top YouTube `--comments N`, and mixed photo + video Instagram Carousels (`--carousel`) or local folders.
- **YouTube Intelligence & Smart Slicing:** Automatic chapters, Most-Replayed heatmap peaks, manual-over-auto subtitle priority, local `.srt`/`.vtt` sidecar support, and `yt-dlp --download-sections` slice downloads.
- **Universal Agent Discovery & Safe Cleanup:** Auto-registers skills across Antigravity, Claude Code, Codex, Cursor, Gemini CLI, Windsurf, OpenCode, and Copilot; `unspool doctor` checks Deno/JS runtimes and `yt-dlp` freshness.
