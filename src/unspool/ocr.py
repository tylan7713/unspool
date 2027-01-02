"""On-screen OCR for extracted frames: zero-install macOS Apple Vision + cross-platform tesseract."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

from .media import ensure_path

_VISION_COMPILE_LOCK = threading.Lock()
_VISION_EXEC_LOCK = threading.Lock()

URL_RE = re.compile(r"\bhttps?://[^\s<>\"')\]}]+", re.IGNORECASE)

VISION_SWIFT_SOURCE = r"""
import Foundation
import Vision

guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: vision_ocr <manifest.json>\n", stderr)
    exit(2)
}

let manifestURL = URL(fileURLWithPath: CommandLine.arguments[1])
guard let raw = try? Data(contentsOf: manifestURL),
      let paths = try? JSONSerialization.jsonObject(with: raw) as? [String] else {
    fputs("Invalid manifest JSON\n", stderr)
    exit(2)
}

func recognize(url: URL, cpuOnly: Bool) throws -> [String] {
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.usesLanguageCorrection = true
    if cpuOnly {
        req.usesCPUOnly = true
    }
    let handler = VNImageRequestHandler(url: url, options: [:])
    try handler.perform([req])
    return (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }
}

var results: [String: [String]] = [:]
var errors: [String: String] = [:]

for path in paths {
    autoreleasepool {
        guard FileManager.default.fileExists(atPath: path) else {
            results[path] = []
            errors[path] = "File not found: \(path)"
            return
        }
        let url = URL(fileURLWithPath: path)
        do {
            results[path] = try recognize(url: url, cpuOnly: false)
        } catch {
            do {
                results[path] = try recognize(url: url, cpuOnly: true)
            } catch let cpuErr {
                results[path] = []
                errors[path] = "\(cpuErr)"
            }
        }
    }
}

let payload: [String: Any] = ["results": results, "errors": errors]
let outData = try JSONSerialization.data(withJSONObject: payload)
FileHandle.standardOutput.write(outData)
"""


def detect_ocr_backends() -> dict[str, str]:
    """Return available local OCR backends (`vision` on macOS with swiftc, `tesseract` cross-platform)."""
    ensure_path()
    found: dict[str, str] = {}
    if platform.system() == "Darwin":
        swiftc = shutil.which("swiftc") or ("/usr/bin/swiftc" if Path("/usr/bin/swiftc").is_file() else None)
        if swiftc:
            found["vision"] = swiftc
    if tesseract := shutil.which("tesseract"):
        found["tesseract"] = tesseract
    return found


@contextlib.contextmanager
def _advisory_file_lock(lock_path: Path) -> Iterator[None]:
    """Cross-process POSIX advisory lock (best-effort no-op on Windows or read-only dirs)."""
    if fcntl is None:
        yield
        return
    fh = None
    try:
        fh = lock_path.open("a+", encoding="utf-8")
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    except OSError:
        if fh is not None:
            with contextlib.suppress(OSError):
                fh.close()
        fh = None
    try:
        yield
    finally:
        if fh is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                fh.close()


def _get_or_compile_vision_binary(swiftc: str) -> tuple[Path | None, str | None]:
    """Compile and cache the tiny Apple Vision OCR binary once so repeated runs execute cleanly."""
    digest = hashlib.sha256(VISION_SWIFT_SOURCE.encode("utf-8")).hexdigest()[:12]
    cache_candidates = [
        Path.home() / ".cache" / "unspool" / "ocr",
        Path(tempfile.gettempdir()) / f"unspool-ocr-{os.getuid() if hasattr(os, 'getuid') else 'user'}",
    ]
    work_dir: Path | None = None
    for cand in cache_candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / f".write_test_{uuid.uuid4().hex[:8]}"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            work_dir = cand
            break
        except OSError:  # noqa: S112
            continue

    if work_dir is None:
        return None, "Could not find a writable cache directory for Apple Vision OCR helper."

    bin_path = work_dir / f"vision_ocr_{digest}"
    if bin_path.is_file() and os.access(bin_path, os.X_OK):
        return bin_path, None

    with _VISION_COMPILE_LOCK, _advisory_file_lock(work_dir / f".compile_{digest}.lock"):
        # Re-check inside lock in case a sibling thread or process just finished compiling it
        if bin_path.is_file() and os.access(bin_path, os.X_OK):
            return bin_path, None

        token = uuid.uuid4().hex[:10]
        src_path = work_dir / f"vision_ocr_{digest}.{token}.swift"
        tmp_bin = work_dir / f"vision_ocr_{digest}.{token}.tmp"
        mod_cache = work_dir / "swift_modcache"
        mod_cache.mkdir(parents=True, exist_ok=True)

        env = {
            **os.environ,
            "CLANG_MODULE_CACHE_PATH": str(mod_cache),
            "SWIFT_MODULECACHE_PATH": str(mod_cache),
        }
        try:
            src_path.write_text(VISION_SWIFT_SOURCE, encoding="utf-8")
            proc = subprocess.run(
                [swiftc, "-O", "-module-cache-path", str(mod_cache), str(src_path), "-o", str(tmp_bin)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=90,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            tmp_bin.unlink(missing_ok=True)
            return None, f"Failed compiling macOS Vision OCR helper: {exc}"
        finally:
            src_path.unlink(missing_ok=True)

        if proc.returncode != 0 or not tmp_bin.is_file():
            tmp_bin.unlink(missing_ok=True)
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            tail = err[-1] if err else f"exit {proc.returncode}"
            return None, f"swiftc failed compiling Vision OCR helper: {tail}"

        tmp_bin.replace(bin_path)
        return bin_path, None


def _run_vision_ocr(image_paths: list[Path], swiftc: str) -> tuple[dict[str, list[str]], str | None]:
    bin_path, compile_err = _get_or_compile_vision_binary(swiftc)
    if bin_path is None:
        return {}, compile_err

    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        manifest_path = Path(tf.name)
        json.dump([str(p) for p in image_paths], tf)

    # Serialize macOS Vision invocations across threads & sibling CLI processes so parallel batches
    # do not contend on macOS's shared Vision/ANE daemon and cause spurious timeouts.
    try:
        with _VISION_EXEC_LOCK, _advisory_file_lock(bin_path.parent / ".vision_exec.lock"):
            proc = subprocess.run(
                [str(bin_path), str(manifest_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=max(90, len(image_paths) * 6),
            )
    except (OSError, subprocess.SubprocessError) as exc:
        return {}, f"macOS Vision OCR execution failed: {exc}"
    finally:
        manifest_path.unlink(missing_ok=True)

    if proc.returncode != 0 or not proc.stdout.strip():
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        return {}, f"macOS Vision OCR failed: {err[-1] if err else f'exit {proc.returncode}'}"

    try:
        payload = json.loads(proc.stdout)
    except ValueError as exc:
        return {}, f"macOS Vision OCR returned invalid JSON: {exc}"

    raw_results = payload.get("results") or {}
    raw_errors = payload.get("errors") or {}
    note = None
    if raw_errors and not any(raw_results.values()):
        first_err = next(iter(raw_errors.values()))
        note = f"macOS Vision OCR could not decode frames in this environment: {first_err}"
    return {str(k): [str(line).strip() for line in (v or []) if str(line).strip()] for k, v in raw_results.items()}, note


def _run_tesseract_ocr(image_paths: list[Path], tesseract_bin: str) -> tuple[dict[str, list[str]], str | None]:
    def ocr_one(path: Path) -> tuple[str, list[str]]:
        try:
            proc = subprocess.run(
                [tesseract_bin, str(path), "stdout", "--psm", "6"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            if proc.returncode != 0:
                return str(path), []
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            return str(path), lines
        except (OSError, subprocess.SubprocessError):
            return str(path), []

    workers = min(4, max(1, len(image_paths)))
    if workers == 1:
        pairs = [ocr_one(p) for p in image_paths]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(ocr_one, image_paths))
    return dict(pairs), None


def run_ocr_on_frames(
    frames: list[dict],
    *,
    backend: str = "auto",
) -> dict | None:
    """Extract on-screen text from frames using macOS Apple Vision or tesseract.

    Mutates each frame dict in-place with `ocr_lines` and `ocr_text` when text is found,
    and returns a deduplicated `ocr` summary block (including detected on-screen URLs).
    """
    if backend == "off" or not frames:
        return None

    available = detect_ocr_backends()
    if backend == "auto":
        if not available:
            return {
                "ok": False,
                "backend": None,
                "frames_scanned": 0,
                "frames_with_text": 0,
                "unique_entries": [],
                "urls_detected": [],
                "note": (
                    "No local OCR backend found (checked macOS Apple Vision swiftc and tesseract). "
                    "Install tesseract (e.g. `brew install tesseract` or `sudo apt-get install tesseract-ocr`)."
                ),
            }
        chosen = next(iter(available))
    else:
        if backend not in available:
            return {
                "ok": False,
                "backend": backend,
                "frames_scanned": 0,
                "frames_with_text": 0,
                "unique_entries": [],
                "urls_detected": [],
                "note": f"Requested OCR backend '{backend}' is not available on this system.",
            }
        chosen = backend

    image_paths = [Path(f["path"]) for f in frames if Path(f["path"]).is_file()]
    if not image_paths:
        return None

    if chosen == "vision":
        per_path, note = _run_vision_ocr(image_paths, available[chosen])
        # Automatic fallback to tesseract if Vision fails (e.g., restricted sandbox) and tesseract exists
        if note and backend == "auto" and "tesseract" in available:
            chosen = "tesseract"
            per_path, note = _run_tesseract_ocr(image_paths, available["tesseract"])
    else:
        per_path, note = _run_tesseract_ocr(image_paths, available[chosen])

    unique_entries: list[dict] = []
    urls_seen: set[str] = set()
    urls_ordered: list[str] = []
    prev_norm = ""
    frames_with_text = 0

    for fr in frames:
        lines = per_path.get(str(fr["path"])) or []
        if not lines:
            continue
        frames_with_text += 1
        joined = "\n".join(lines)
        fr["ocr_lines"] = lines
        fr["ocr_text"] = joined

        for match in URL_RE.findall(joined):
            cleaned_url = match.rstrip(".,;:)")
            if cleaned_url not in urls_seen:
                urls_seen.add(cleaned_url)
                urls_ordered.append(cleaned_url)

        norm = re.sub(r"\s+", " ", joined).strip().lower()
        if norm and norm != prev_norm:
            prev_norm = norm
            unique_entries.append({
                "frame_index": fr["index"],
                "timestamp": fr["timestamp"],
                "seconds": fr["seconds"],
                "text": joined,
            })

    return {
        "ok": note is None,
        "backend": chosen,
        "frames_scanned": len(image_paths),
        "frames_with_text": frames_with_text,
        "unique_entry_count": len(unique_entries),
        "unique_entries": unique_entries,
        "urls_detected": urls_ordered[:30],
        "note": note,
    }
