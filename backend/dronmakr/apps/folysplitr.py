"""
folysplitr routes and helpers.
"""

from __future__ import annotations

import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from flask import jsonify, request, send_from_directory
from werkzeug.utils import secure_filename
from dronmakr.audio.process_sample import trim_sample_start, trim_sample_end, reverse_sample
from dronmakr.processing.processing_actions import (
    apply_processing_command,
    get_processing_actions_payload,
    parse_single_processing_spec,
)
from dronmakr.core.bundle_paths import resolve_ffmpeg_executable
from dronmakr.core.utils import get_latest_exports, refresh_managed_path_constants
import dronmakr.core.utils as managed_paths

ROOT_DIR: Path | None = None
RECORDINGS_DIR: Path | None = None
SPLITS_DIR: Path | None = None
FOLYSPLITR_UNDO_DIR: Path | None = None
MAX_RECORDING_BYTES = 300 * 1024 * 1024
SPLIT_CATEGORIES = [
    "kick",
    "hihat",
    "perc",
    "tom",
    "snare",
    "shaker",
    "clap",
    "cymbal",
    "fx",
    "synth",
    "instrument",
    "misc",
    "vox",
    "soundscape",
    "trash",
    "archive",
]

_ALLOWED_EXTENSIONS = {
    ".wav",
    ".webm",
    ".ogg",
    ".mp3",
    ".m4a",
    ".aac",
    ".flac",
}

_MIME_TO_EXTENSION = {
    "audio/wav": ".wav",
    "audio/wave": ".wav",
    "audio/x-wav": ".wav",
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
    "audio/aac": ".aac",
    "audio/flac": ".flac",
}


def refresh_folysplitr_paths() -> None:
    """Rebind folysplitr storage paths after FILES_ROOT changes."""
    global ROOT_DIR, RECORDINGS_DIR, SPLITS_DIR, FOLYSPLITR_UNDO_DIR
    from dronmakr.core.paths import get_files_root_path
    from dronmakr.core.settings import has_configured_files_root

    if not has_configured_files_root():
        ROOT_DIR = None
        RECORDINGS_DIR = None
        SPLITS_DIR = None
        FOLYSPLITR_UNDO_DIR = None
        return
    ROOT_DIR = get_files_root_path(ensure=False)
    RECORDINGS_DIR = ROOT_DIR / "recordings"
    SPLITS_DIR = ROOT_DIR / "splits"
    FOLYSPLITR_UNDO_DIR = ROOT_DIR / "temp" / "folysplitr_undo"


def _require_root_dir() -> Path:
    if ROOT_DIR is None:
        refresh_folysplitr_paths()
    if ROOT_DIR is None:
        raise ValueError("FILES_ROOT is not configured")
    return ROOT_DIR


def ensure_recordings_dir() -> Path:
    """Ensure recordings directory exists."""
    root = _require_root_dir()
    from dronmakr.core.settings import ensure_managed_files_root

    ensure_managed_files_root(str(root))
    recordings = root / "recordings"
    recordings.mkdir(parents=True, exist_ok=True)
    global RECORDINGS_DIR
    RECORDINGS_DIR = recordings
    return recordings


def ensure_splits_dirs() -> Path:
    """Ensure splits root and category directories exist."""
    root = _require_root_dir()
    from dronmakr.core.settings import ensure_managed_files_root

    ensure_managed_files_root(str(root))
    splits = root / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    for category in SPLIT_CATEGORIES:
        (splits / category).mkdir(parents=True, exist_ok=True)
    global SPLITS_DIR
    SPLITS_DIR = splits
    return splits


def _resolve_audio_path(file_ref: str) -> Path | None:
    root = _require_root_dir()
    recordings_dir = RECORDINGS_DIR or (root / "recordings")
    cleaned = (file_ref or "").strip().lstrip("/")
    if not cleaned:
        return None
    if cleaned.startswith("recordings/"):
        candidate = root / cleaned
    elif cleaned.startswith("splits/"):
        candidate = root / cleaned
    elif cleaned.startswith("exports/"):
        candidate = root / cleaned
    else:
        candidate = recordings_dir / cleaned
    try:
        resolved = candidate.resolve(strict=False)
    except OSError:
        return None
    if not str(resolved).startswith(str(root.resolve())):
        return None
    return resolved


_SPLIT_RECORDING_NAME_RE = re.compile(r"^(?P<base>.+)-split-(?P<idx>\d+)(?:-\d+)?$")


def _path_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _split_recording_parts(path: Path) -> tuple[str, int] | None:
    match = _SPLIT_RECORDING_NAME_RE.match(path.stem)
    if not match:
        return None
    return match.group("base"), int(match.group("idx"))


def _sort_recordings_queue(paths: list[Path]) -> list[Path]:
    """
    Newest recording sessions first; split siblings in split-01, -02, … order.

    Per-file mtimes are not used to order siblings — Windows assigns a newer mtime
    to each segment as it is written, which would reverse the list on that platform.
    """
    singles: list[tuple[float, Path]] = []
    split_groups: dict[str, list[Path]] = {}
    for path in paths:
        parts = _split_recording_parts(path)
        if parts is not None:
            split_groups.setdefault(parts[0], []).append(path)
        else:
            singles.append((_path_mtime(path), path))

    grouped: list[tuple[float, str, list[Path]]] = []
    for base, files in split_groups.items():
        files.sort(key=lambda p: (_split_recording_parts(p) or ("", 0))[1])
        group_mtime = max(_path_mtime(p) for p in files)
        grouped.append((group_mtime, base, files))

    grouped.sort(key=lambda item: (-item[0], item[1]))
    singles.sort(key=lambda item: -item[0])

    ordered: list[Path] = []
    gi, si = 0, 0
    while gi < len(grouped) or si < len(singles):
        group_time = grouped[gi][0] if gi < len(grouped) else float("-inf")
        single_time = singles[si][0] if si < len(singles) else float("-inf")
        if group_time >= single_time and gi < len(grouped):
            ordered.extend(grouped[gi][2])
            gi += 1
        elif si < len(singles):
            ordered.append(singles[si][1])
            si += 1
        else:
            ordered.extend(grouped[gi][2])
            gi += 1
    return ordered


def _recordings_queue_sort_key(path: Path) -> tuple[float, str, int, str]:
    """Legacy single-path key — prefer :func:`_sort_recordings_queue`."""
    parts = _split_recording_parts(path)
    if parts is not None:
        base, idx = parts
        return (0.0, base, idx, path.name)
    return (-_path_mtime(path), path.stem, 0, path.name)


def _sanitize_folysplitr_collection_name(name: str) -> str:
    """Lowercase kebab-case: only a-z and hyphen; default split."""
    s = (name or "").strip().lower()
    s = re.sub(r"[^a-z-]+", "-", s)
    s = re.sub(r"-+", "-", s).strip("-")
    return s or "split"


def _folysplitr_export_stem_prefix(destination: str, collection_kebab: str) -> str:
    """Stem before numeric id: folysplitr___kick___split___"""
    return f"folysplitr___{destination}___{collection_kebab}___"


def _next_organize_export_path(
    target_dir: Path, destination: str, collection_kebab: str, ext: str
) -> Path:
    """Pick folysplitr___dest___collection___0, ___1, ... in target_dir."""
    prefix = _folysplitr_export_stem_prefix(destination, collection_kebab)
    n = 0
    while True:
        candidate = target_dir / f"{prefix}{n}{ext}"
        if not candidate.exists():
            return candidate
        n += 1


def _public_audio_payload(file_path: Path) -> dict:
    rel = file_path.relative_to(ROOT_DIR).as_posix()
    if rel.startswith("recordings/"):
        url = "/" + rel
    elif rel.startswith("splits/"):
        url = "/" + rel
    elif rel.startswith("exports/"):
        url = "/" + rel
    else:
        url = f"/recordings/{file_path.name}"
    return {
        "path": rel,
        "filename": file_path.name,
        "url": url,
        "size": file_path.stat().st_size,
        "folder": file_path.parent.name,
    }


def _safe_split_bounds(start_s: float, end_s: float, duration_s: float) -> tuple[float, float]:
    start = max(0.0, min(float(start_s), duration_s))
    end = max(0.0, min(float(end_s), duration_s))
    if end < start:
        start, end = end, start
    return start, end


def _sanitize_markers(markers: list[float], duration_s: float) -> list[float]:
    out = [0.0, float(duration_s)]
    for marker in markers:
        try:
            t = float(marker)
        except (TypeError, ValueError):
            continue
        t = max(0.0, min(float(duration_s), t))
        if 0.0 < t < duration_s:
            out.append(t)
    out.sort()
    dedup: list[float] = []
    for t in out:
        if not dedup or abs(t - dedup[-1]) > 0.005:
            dedup.append(t)
    return dedup


def _ensure_folysplitr_undo_dir() -> Path:
    FOLYSPLITR_UNDO_DIR.mkdir(parents=True, exist_ok=True)
    return FOLYSPLITR_UNDO_DIR


def _undo_snapshot_path_for(file_path: Path) -> Path:
    _ensure_folysplitr_undo_dir()
    key = hashlib.sha1(str(file_path.resolve()).encode("utf-8")).hexdigest()
    return FOLYSPLITR_UNDO_DIR / f"{key}.wav"


def _save_undo_snapshot(file_path: Path) -> None:
    if not file_path.exists() or not file_path.is_file():
        return
    snapshot = _undo_snapshot_path_for(file_path)
    shutil.copy2(file_path, snapshot)


def _guess_extension(filename: str, content_type: str) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext in _ALLOWED_EXTENSIONS:
        return ext
    if content_type in _MIME_TO_EXTENSION:
        return _MIME_TO_EXTENSION[content_type]
    guessed = mimetypes.guess_extension(content_type or "")
    if guessed and guessed.lower() in _ALLOWED_EXTENSIONS:
        return guessed.lower()
    return ".webm"


# One 16-bit LSB: anything at or below this is digital silence (allows for dither).
_SILENT_CHANNEL_PEAK = 1.0 / 32768.0


def _fill_silent_channel(wav_path: Path) -> bool:
    """Copy the live channel over a silent one in a 2-channel WAV.

    Some browsers (iOS Safari) honour a stereo capture request with a mono mic by
    filling only the first channel, leaving the other at digital silence. That plays
    back hard-panned left, so treat it as mono and duplicate it. Returns True if the
    file was rewritten.
    """
    try:
        audio, sr = sf.read(str(wav_path), always_2d=True, dtype="float32")
    except Exception:
        return False
    if audio.shape[1] != 2 or audio.shape[0] == 0:
        return False
    peaks = np.max(np.abs(audio), axis=0)
    silent = peaks <= _SILENT_CHANNEL_PEAK
    if silent.all() or not silent.any():
        return False
    live = audio[:, 0] if not silent[0] else audio[:, 1]
    info = sf.info(str(wav_path))
    sf.write(str(wav_path), np.column_stack([live, live]), sr, subtype=info.subtype)
    return True


def _convert_to_wav(source_path: Path, target_path: Path) -> tuple[bool, str]:
    """Convert any supported input audio to WAV using ffmpeg."""
    ffmpeg_exe = resolve_ffmpeg_executable()
    ffmpeg_bin = str(ffmpeg_exe) if ffmpeg_exe is not None else None
    if not ffmpeg_bin:
        return False, (
            "ffmpeg was not found — install FFmpeg on PATH, set DRONMAKR_FFMPEG_PATH, "
            "or build the desktop bundle with scripts/vendor_ffmpeg.py so resources/ffmpeg/ffmpeg is bundled."
        )
    try:
        result = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(source_path),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(target_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return False, f"Failed to run ffmpeg: {exc}"

    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        if detail:
            detail = " " + detail.splitlines()[-1]
        return False, f"Audio conversion failed.{detail}"
    return True, ""


def register_folysplitr(app):
    """Register folysplitr API routes."""

    @app.route("/api/folysplitr/recordings", methods=["POST"])
    def api_folysplitr_recording_upload():
        ensure_recordings_dir()
        ensure_splits_dirs()
        incoming = request.files.get("file")
        if incoming is None:
            return jsonify({"ok": False, "error": "Missing file"}), 400

        incoming.seek(0, 2)
        size = incoming.tell()
        incoming.seek(0)
        if size <= 0:
            return jsonify({"ok": False, "error": "Recording is empty"}), 400
        if size > MAX_RECORDING_BYTES:
            return jsonify({"ok": False, "error": "Recording exceeds size limit"}), 400

        original_name = secure_filename(incoming.filename or "").strip()
        content_type = (incoming.content_type or "").strip().lower()
        is_import = (request.form.get("source") or "").strip().lower() == "import"
        if is_import and Path(original_name).suffix.lower() not in _ALLOWED_EXTENSIONS:
            supported = ", ".join(sorted(_ALLOWED_EXTENSIONS))
            return jsonify(
                {
                    "ok": False,
                    "error": f"Unsupported audio format ({original_name or 'unnamed'}). Supported: {supported}",
                }
            ), 400
        extension = _guess_extension(original_name, content_type)

        stem = Path(original_name).stem if original_name else "recording"
        stem = secure_filename(stem).strip() or "recording"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_name = f"{timestamp}_{stem}.wav"
        save_path = RECORDINGS_DIR / saved_name
        counter = 2
        while save_path.exists():
            saved_name = f"{timestamp}_{stem}-{counter}.wav"
            save_path = RECORDINGS_DIR / saved_name
            counter += 1

        with tempfile.TemporaryDirectory(prefix="folysplitr_") as temp_dir:
            temp_input = Path(temp_dir) / f"incoming{extension}"
            incoming.save(temp_input)
            ok, error_message = _convert_to_wav(temp_input, save_path)
            if not ok:
                return jsonify({"ok": False, "error": error_message}), 500
            if not is_import:
                _fill_silent_channel(save_path)

        return jsonify(
            {
                "ok": True,
                "filename": saved_name,
                "url": f"/recordings/{saved_name}",
                "size": save_path.stat().st_size,
            }
        )

    @app.route("/api/folysplitr/recordings", methods=["GET"])
    def api_folysplitr_recordings_list():
        ensure_recordings_dir()
        ensure_splits_dirs()
        files = []
        audio_files: list[Path] = []
        # Splitr queue is recordings-only. Files moved to splits/* leave the queue.
        for file in RECORDINGS_DIR.glob("*.wav"):
            if file.is_file():
                audio_files.append(file)
        for file in _sort_recordings_queue(audio_files):
            files.append(_public_audio_payload(file))
        return jsonify({"ok": True, "files": files})

    @app.route("/recordings/<path:filename>")
    def folysplitr_recording_file(filename):
        ensure_recordings_dir()
        return send_from_directory(RECORDINGS_DIR, filename)

    @app.route("/splits/<path:filename>")
    def folysplitr_split_file(filename):
        ensure_splits_dirs()
        return send_from_directory(SPLITS_DIR, filename)

    @app.route("/api/folysplitr/processing-actions", methods=["GET"])
    def api_folysplitr_processing_actions():
        payload = get_processing_actions_payload()
        payload["splitCategories"] = list(SPLIT_CATEGORIES)
        return jsonify({"ok": True, **payload})

    @app.route("/api/folysplitr/duplicate", methods=["POST"])
    def api_folysplitr_duplicate():
        ensure_recordings_dir()
        ensure_splits_dirs()
        params = request.get_json(silent=True) or {}
        source = _resolve_audio_path(params.get("path", ""))
        if source is None or not source.exists() or not source.is_file():
            return jsonify({"ok": False, "error": "File does not exist"}), 404
        stem, ext = source.stem, source.suffix
        base_name = f"{stem}-copy{ext}"
        target = source.parent / base_name
        counter = 2
        while target.exists():
            target = source.parent / f"{stem}-copy{counter}{ext}"
            counter += 1
        shutil.copy2(source, target)
        return jsonify({"ok": True, "file": _public_audio_payload(target)})

    @app.route("/api/folysplitr/process", methods=["POST"])
    def api_folysplitr_process():
        ensure_recordings_dir()
        ensure_splits_dirs()
        params = request.get_json(silent=True) or {}
        source = _resolve_audio_path(params.get("path", ""))
        command = (params.get("command") or "").strip()
        processing_spec = (params.get("processing_spec") or "").strip()
        if source is None or not source.exists() or not source.is_file():
            return jsonify({"ok": False, "error": "File does not exist"}), 404
        if not command and not processing_spec:
            return jsonify({"ok": False, "error": "Missing command"}), 400
        try:
            _save_undo_snapshot(source)
            if processing_spec:
                action = parse_single_processing_spec(processing_spec)
                apply_processing_command(
                    str(source),
                    action.get("command", ""),
                    action.get("params") or {},
                )
            elif command == "trim_sample_start":
                trim_sample_start(str(source), float(params.get("seconds", 0)))
            elif command == "trim_sample_end":
                trim_sample_end(str(source), float(params.get("seconds", 0)))
            elif command == "reverse_sample":
                reverse_sample(str(source))
            else:
                apply_processing_command(str(source), command, params)
        except (ValueError, TypeError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:  # noqa: BLE001
            return jsonify({"ok": False, "error": f"Failed to process sample: {exc}"}), 500
        return jsonify({"ok": True, "file": _public_audio_payload(source)})

    @app.route("/api/folysplitr/undo", methods=["POST"])
    def api_folysplitr_undo():
        params = request.get_json(silent=True) or {}
        source = _resolve_audio_path(params.get("path", ""))
        if source is None or not source.exists() or not source.is_file():
            return jsonify({"ok": False, "error": "File does not exist"}), 404
        snapshot = _undo_snapshot_path_for(source)
        if not snapshot.exists():
            return jsonify({"ok": False, "error": "No audio undo available"}), 400
        try:
            shutil.copy2(snapshot, source)
            snapshot.unlink(missing_ok=True)
        except OSError as exc:
            return jsonify({"ok": False, "error": f"Undo failed: {exc}"}), 500
        return jsonify({"ok": True, "file": _public_audio_payload(source)})

    @app.route("/api/folysplitr/organize", methods=["POST"])
    def api_folysplitr_organize():
        ensure_recordings_dir()
        ensure_splits_dirs()
        params = request.get_json(silent=True) or {}
        source = _resolve_audio_path(params.get("path", ""))
        destination = (params.get("destination") or "").strip().lower()
        if source is None or not source.exists() or not source.is_file():
            return jsonify({"ok": False, "error": "File does not exist"}), 404
        if destination == "exports":
            refresh_managed_path_constants()
            target_dir = Path(managed_paths.EXPORTS_DIR)
            target_dir.mkdir(parents=True, exist_ok=True)
        elif destination in SPLIT_CATEGORIES:
            target_dir = SPLITS_DIR / destination
            target_dir.mkdir(parents=True, exist_ok=True)
        else:
            return jsonify({"ok": False, "error": "Invalid split destination"}), 400
        ext = source.suffix.lower() if source.suffix else ".wav"
        if ext not in _ALLOWED_EXTENSIONS:
            ext = ".wav"

        if destination in ("trash", "archive"):
            target_name = secure_filename(source.name) or source.name
            target = target_dir / target_name
            counter = 2
            while target.exists():
                stem, ext_legacy = os.path.splitext(target_name)
                target = target_dir / f"{stem}-{counter}{ext_legacy}"
                counter += 1
        else:
            raw_collection = params.get("collectionName", params.get("collection_name", "split"))
            collection_kebab = _sanitize_folysplitr_collection_name(
                raw_collection if isinstance(raw_collection, str) else "split"
            )
            target = _next_organize_export_path(target_dir, destination, collection_kebab, ext)

        shutil.move(str(source), str(target))
        if destination == "exports":
            try:
                from dronmakr.apps.auditionr import _emit_folder_counts, _socket_broadcast

                _socket_broadcast("exports", {"files": get_latest_exports()})
                _emit_folder_counts()
            except Exception:
                pass
        return jsonify({"ok": True, "file": _public_audio_payload(target)})

    @app.route("/api/folysplitr/reveal", methods=["POST"])
    def api_folysplitr_reveal():
        """Reveal a recordings/, splits/, or exports/ file in the system file manager."""
        params = request.get_json(silent=True) or {}
        source = _resolve_audio_path(params.get("path", ""))
        if source is None or not source.exists() or not source.is_file():
            return jsonify({"ok": False, "error": "File does not exist"}), 404
        file_path = str(source.resolve())
        try:
            if sys.platform == "darwin":
                subprocess.run(["open", "-R", file_path], check=True)
            elif sys.platform == "win32":
                subprocess.run(
                    ["explorer", "/select," + file_path],
                    check=True,
                    shell=False,
                )
            else:
                parent = os.path.dirname(file_path)
                subprocess.run(["xdg-open", parent], check=True)
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            return jsonify({"ok": False, "error": f"Could not reveal file: {exc}"}), 500
        return jsonify({"ok": True})

    @app.route("/api/folysplitr/prepare-drag-copy", methods=["POST"])
    def api_folysplitr_prepare_drag_copy():
        """Copy the active sample into saved/ so a DAW drag references a stable file."""
        params = request.get_json(silent=True) or {}
        source = _resolve_audio_path(params.get("path", ""))
        if source is None or not source.exists() or not source.is_file():
            return jsonify({"error": "File does not exist"}), 404
        from dronmakr.core.utils import allocate_dragged_saved_filename

        saved_dir = _require_root_dir() / "saved"
        saved_dir.mkdir(parents=True, exist_ok=True)
        dest_name = allocate_dragged_saved_filename(source.name, str(saved_dir))
        dest_path = saved_dir / dest_name
        shutil.copy2(source, dest_path)
        return jsonify({"success": True, "absPath": str(dest_path.resolve()), "name": dest_name})

    @app.route("/api/folysplitr/split", methods=["POST"])
    def api_folysplitr_split():
        ensure_recordings_dir()
        ensure_splits_dirs()
        params = request.get_json(silent=True) or {}
        source = _resolve_audio_path(params.get("path", ""))
        if source is None or not source.exists() or not source.is_file():
            return jsonify({"ok": False, "error": "File does not exist"}), 404

        try:
            audio, sample_rate = sf.read(str(source))
        except Exception as exc:  # noqa: BLE001
            return jsonify({"ok": False, "error": f"Could not read audio: {exc}"}), 500

        if audio.size == 0:
            return jsonify({"ok": False, "error": "Audio file is empty"}), 400
        total_samples = audio.shape[0]
        duration = total_samples / float(sample_rate)
        markers = params.get("markers", [])
        if not isinstance(markers, list):
            return jsonify({"ok": False, "error": "markers must be a list"}), 400
        bounds = _sanitize_markers(markers, duration)
        segments = []
        for i in range(len(bounds) - 1):
            start, end = _safe_split_bounds(bounds[i], bounds[i + 1], duration)
            if (end - start) >= 0.01:
                segments.append((start, end))
        segments.sort(key=lambda pair: pair[0])
        if not segments:
            return jsonify({"ok": False, "error": "No valid split segments"}), 400

        stem, ext = source.stem, source.suffix
        created_files: list[Path] = []
        for idx, (start, end) in enumerate(segments, start=1):
            start_i = int(round(start * sample_rate))
            end_i = int(round(end * sample_rate))
            if end_i <= start_i:
                continue
            segment = audio[start_i:end_i]
            target = source.parent / f"{stem}-split-{idx:02d}{ext}"
            counter = 2
            while target.exists():
                target = source.parent / f"{stem}-split-{idx:02d}-{counter}{ext}"
                counter += 1
            sf.write(str(target), segment, sample_rate)
            created_files.append(target)

        if not created_files:
            return jsonify({"ok": False, "error": "No split files were created"}), 400
        created_files = _sort_recordings_queue(created_files)
        original_path = source.relative_to(ROOT_DIR).as_posix()
        try:
            source.unlink()
        except OSError as exc:
            return jsonify({"ok": False, "error": f"Failed to remove original file: {exc}"}), 500

        files_payload = [_public_audio_payload(path) for path in created_files]
        return jsonify(
            {
                "ok": True,
                "files": files_payload,
                "activeFile": files_payload[0],
                "originalPath": original_path,
            }
        )

    @app.route("/api/folysplitr/markers/autodetect", methods=["POST"])
    def api_folysplitr_markers_autodetect():
        params = request.get_json(silent=True) or {}
        source = _resolve_audio_path(params.get("path", ""))
        if source is None or not source.exists() or not source.is_file():
            return jsonify({"ok": False, "error": "File does not exist"}), 404
        mode = str(params.get("mode", "transient")).strip().lower()
        try:
            threshold = float(params.get("threshold", 0.35))
        except (TypeError, ValueError):
            threshold = 0.35
        threshold = max(0.01, min(1.0, threshold))
        try:
            min_gap_ms = float(params.get("min_gap_ms", 60))
        except (TypeError, ValueError):
            min_gap_ms = 60.0
        min_gap_ms = max(10.0, min(500.0, min_gap_ms))
        try:
            beat_division = int(params.get("beat_division", 4))
        except (TypeError, ValueError):
            beat_division = 4
        if beat_division not in (1, 2, 4, 8, 16):
            beat_division = 4
        try:
            tempo_bpm = float(params.get("tempo_bpm", 120))
        except (TypeError, ValueError):
            tempo_bpm = 120.0
        tempo_bpm = max(40.0, min(260.0, tempo_bpm))

        try:
            audio, sample_rate = sf.read(str(source), always_2d=True)
        except Exception as exc:  # noqa: BLE001
            return jsonify({"ok": False, "error": f"Could not read audio: {exc}"}), 500
        if audio.size == 0:
            return jsonify({"ok": False, "markers": []})

        mono = np.mean(np.abs(audio), axis=1).astype(np.float32)
        peak = float(np.max(mono)) if mono.size else 0.0
        if peak <= 1e-12:
            return jsonify({"ok": True, "markers": []})
        norm = mono / peak
        refractory = max(1, int(sample_rate * (min_gap_ms / 1000.0)))
        marker_indexes: list[int] = []
        duration = audio.shape[0] / float(sample_rate)

        if mode == "level":
            smooth_window = max(1, int(sample_rate * 0.02))
            if smooth_window > 1:
                kernel = np.ones(smooth_window, dtype=np.float32) / smooth_window
                norm = np.convolve(norm, kernel, mode="same")
            i = 0
            n = norm.shape[0]
            while i < n:
                if norm[i] >= threshold:
                    marker_indexes.append(i)
                    i += refractory
                    continue
                i += 1
        elif mode == "transient":
            flux = np.diff(norm, prepend=norm[0])
            flux = np.maximum(flux, 0.0)
            flux_peak = float(np.max(flux)) if flux.size else 0.0
            if flux_peak > 1e-12:
                flux = flux / flux_peak
            i = 1
            n = flux.shape[0]
            while i < n:
                if flux[i] >= threshold:
                    marker_indexes.append(i)
                    i += refractory
                    continue
                i += 1
        elif mode == "beat":
            envelope = np.abs(np.diff(norm, prepend=norm[0]))
            env_peak = float(np.max(envelope)) if envelope.size else 0.0
            if env_peak > 1e-12:
                envelope = envelope / env_peak
            energy = float(np.mean(envelope)) if envelope.size else 0.0
            if energy <= 1e-6:
                marker_indexes = []
            else:
                beats_per_second = tempo_bpm / 60.0
                seconds_per_beat = 1.0 / max(1e-6, beats_per_second)
                step_seconds = seconds_per_beat / max(1, beat_division)
                step = max(1, int(round(sample_rate * step_seconds)))
                marker_indexes = list(range(0, len(norm), step))
        else:
            return jsonify({"ok": False, "error": f"Unknown autodetect mode: {mode}"}), 400

        duration = audio.shape[0] / float(sample_rate)
        markers = [0.0]
        for idx in marker_indexes:
            t = idx / float(sample_rate)
            if t > 0.01 and (not markers or abs(t - markers[-1]) > 0.02):
                markers.append(t)
        if duration > 0:
            markers.append(duration)

        cleaned = []
        for t in sorted(markers):
            if not cleaned or abs(t - cleaned[-1]) > 0.02:
                cleaned.append(float(t))
        return jsonify({"ok": True, "markers": cleaned})

    @app.route("/api/folysplitr/trash/empty", methods=["POST"])
    def api_folysplitr_empty_trash():
        ensure_splits_dirs()
        trash_dir = SPLITS_DIR / "trash"
        removed = 0
        for wav in trash_dir.glob("*.wav"):
            try:
                wav.unlink()
                removed += 1
            except OSError:
                continue
        return jsonify({"ok": True, "removed": removed})

    @app.route("/api/folysplitr/trash/count", methods=["GET"])
    def api_folysplitr_trash_count():
        ensure_splits_dirs()
        trash_dir = SPLITS_DIR / "trash"
        count = sum(1 for wav in trash_dir.glob("*.wav") if wav.is_file())
        return jsonify({"ok": True, "count": count})

    @app.route("/api/folysplitr/archive/count", methods=["GET"])
    def api_folysplitr_archive_count():
        ensure_splits_dirs()
        archive_dir = SPLITS_DIR / "archive"
        count = sum(1 for wav in archive_dir.glob("*.wav") if wav.is_file())
        return jsonify({"ok": True, "count": count})

    @app.route("/api/folysplitr/archive/unarchive", methods=["POST"])
    def api_folysplitr_unarchive():
        ensure_recordings_dir()
        ensure_splits_dirs()
        archive_dir = SPLITS_DIR / "archive"
        moved = 0
        for wav in sorted(archive_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime):
            target = RECORDINGS_DIR / wav.name
            counter = 2
            while target.exists():
                target = RECORDINGS_DIR / f"{wav.stem}-{counter}{wav.suffix}"
                counter += 1
            try:
                shutil.move(str(wav), str(target))
                moved += 1
            except OSError:
                continue
        return jsonify({"ok": True, "moved": moved})
