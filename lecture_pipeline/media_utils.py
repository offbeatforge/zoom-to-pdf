"""Shared utilities for filenames, timestamps, media metadata dates, and FFmpeg audio extraction."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import wave
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from .config import ZOOM_TITLE_TAILS, format_ts  # re-exported for backwards compatibility

GENERIC_ZOOM_TITLES = frozenset({
    "recordings player page",
    "recording player page",
    "zoom recording",
    "zoom cloud recording",
    "cloud recording",
    "cloud recordings",
    "zoom",
    "zoom video",
    "zoom meeting",
    "audio transcript",
    "transcript",
    "video player",
    "player page",
    "loading",
    "loading...",
    "sign in",
    "login",
})


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", name).strip(" ._-")
    return cleaned[:160] if cleaned else ""


def _strip_zoom_title_tails(text: str) -> str:
    candidate = (text or "").strip()
    changed = True
    while changed and candidate:
        changed = False
        for pattern in ZOOM_TITLE_TAILS:
            updated = re.sub(pattern, "", candidate, flags=re.IGNORECASE).strip()
            if updated != candidate:
                candidate = updated
                changed = True
    return candidate


def is_generic_zoom_title(title: str) -> bool:
    """Return True if title is empty or a generic Zoom web player placeholder."""
    cleaned = re.sub(r"\s+", " ", _strip_zoom_title_tails(title)).strip(" -_|•:\t").lower()
    if not cleaned or len(cleaned) < 2:
        return True
    if cleaned in GENERIC_ZOOM_TITLES:
        return True
    if re.fullmatch(r"recordings?\s+player(\s+page)?", cleaned):
        return True
    return False


def extract_clean_title(raw_title: str, h1_text: str, api_title: str = "") -> str:
    """
    Choose the best non-generic lecture title from Zoom API JSON, DOM heading, or page <title>.
    Filters out generic SPA placeholders such as 'Recordings Player Page'.
    """
    for raw_cand in (api_title, h1_text, raw_title):
        stripped = _strip_zoom_title_tails(raw_cand)
        if not stripped or is_generic_zoom_title(stripped):
            continue
        sanitized = sanitize_filename(stripped)
        if sanitized and not is_generic_zoom_title(sanitized):
            return sanitized
    return ""


def unique_path(target: Path) -> Path:
    if not target.exists():
        return target
    stem = target.stem
    suffix = target.suffix
    parent = target.parent
    counter = 2
    while True:
        candidate = parent / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def to_naive_local(dt: Optional[datetime]) -> Optional[datetime]:
    """Convert any offset-aware datetime to local timezone and strip tzinfo so all datetimes are naive."""
    if dt is None:
        return None
    if dt.tzinfo is not None and dt.tzinfo.utcoffset(dt) is not None:
        return dt.astimezone().replace(tzinfo=None)
    return dt.replace(tzinfo=None)


def parse_iso_media_timestamp(raw_ts: str) -> Optional[datetime]:
    """Parse ISO-8601 / QuickTime creation_time string into naive local datetime."""
    cleaned = raw_ts.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        return to_naive_local(dt)
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(cleaned[:19], fmt)
        except ValueError:
            continue
    return None


def parse_zoom_page_date_text(raw_text: str) -> Optional[datetime]:
    """
    Parse Zoom recording page date strings such as:
    - 'Oct 18, 2026 04:01 PM Jerusalem'
    - 'Nov 13, 2026 19:28'
    - '2026-10-18 16:01:00'
    - '18.10.2026 16:01'
    """
    if not raw_text:
        return None
    txt = re.sub(r"\s+", " ", raw_text).strip()

    m_en = re.search(
        r"\b([A-Za-z]{3,9}\s+\d{1,2},\s+\d{4})(?:[\s,]+(\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM)?))?",
        txt,
        flags=re.IGNORECASE,
    )
    if m_en:
        date_part = m_en.group(1).strip()
        time_part = (m_en.group(2) or "").strip()
        combined = f"{date_part} {time_part}".strip()
        for fmt in (
            "%b %d, %Y %I:%M:%S %p",
            "%b %d, %Y %I:%M %p",
            "%B %d, %Y %I:%M:%S %p",
            "%B %d, %Y %I:%M %p",
            "%b %d, %Y %H:%M:%S",
            "%b %d, %Y %H:%M",
            "%B %d, %Y %H:%M:%S",
            "%B %d, %Y %H:%M",
            "%b %d, %Y",
            "%B %d, %Y",
        ):
            try:
                return datetime.strptime(combined, fmt)
            except ValueError:
                continue

    m_iso = re.search(r"\b(\d{4}-\d{2}-\d{2})(?:[\sT]+(\d{2}:\d{2}(?::\d{2})?))?", txt)
    if m_iso:
        combined = f"{m_iso.group(1)} {m_iso.group(2) or ''}".strip()
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                return datetime.strptime(combined, fmt)
            except ValueError:
                continue

    m_eu = re.search(r"\b(\d{1,2}[./]\d{1,2}[./]\d{4})(?:[\s,]+(\d{1,2}:\d{2}))?", txt)
    if m_eu:
        d_norm = m_eu.group(1).replace("/", ".")
        combined = f"{d_norm} {m_eu.group(2) or ''}".strip()
        for fmt in ("%d.%m.%Y %H:%M", "%d.%m.%Y"):
            try:
                return datetime.strptime(combined, fmt)
            except ValueError:
                continue

    return None


def get_media_creation_datetime(file_path: Optional[Path]) -> Optional[datetime]:
    """
    Extract the original media recording timestamp from container metadata via ffprobe
    (format.tags.creation_time or stream.tags.creation_time), falling back to OS file timestamps.
    """
    if file_path is None or not file_path.exists():
        return None

    try:
        cmd = [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_entries",
            "format_tags=creation_time:stream_tags=creation_time",
            str(file_path),
        ]
        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10, creationflags=creationflags)
        if res.returncode == 0 and res.stdout.strip():
            payload = json.loads(res.stdout)
            candidates: List[str] = []
            fmt_tags = (payload.get("format") or {}).get("tags") or {}
            if isinstance(fmt_tags, dict):
                for k, v in fmt_tags.items():
                    if k.lower() == "creation_time" and isinstance(v, str):
                        candidates.append(v)
            for stream in payload.get("streams") or []:
                s_tags = (stream or {}).get("tags") or {}
                if isinstance(s_tags, dict):
                    for k, v in s_tags.items():
                        if k.lower() == "creation_time" and isinstance(v, str):
                            candidates.append(v)
            for raw_val in candidates:
                dt = parse_iso_media_timestamp(raw_val)
                if dt is not None and dt.year >= 2000:
                    return dt
    except Exception:
        pass

    try:
        st = file_path.stat()
        ts_candidates = [float(st.st_mtime), float(st.st_ctime)]
        birth = getattr(st, "st_birthtime", None)
        if birth is not None and birth > 0:
            ts_candidates.append(float(birth))
        valid_ts = [t for t in ts_candidates if t > 946684800]
        if valid_ts:
            return datetime.fromtimestamp(min(valid_ts))
    except Exception:
        pass

    return None


def resolve_lecture_datetime(
    video_path: Optional[Path],
    zoom_page_dt: Optional[datetime] = None,
) -> Tuple[str, str]:
    """
    Determine authentic lecture recording date/time:
    1. Embedded MP4 container creation_time metadata (ffprobe)
    2. Zoom recording page metadata date (if MP4 stream stripped creation_time)
    3. Earliest OS file timestamp fallback
    Returns (display_datetime 'YYYY-MM-DD HH:MM', filename_date_prefix 'YYYY-MM-DD').
    """
    chosen_dt = to_naive_local(get_media_creation_datetime(video_path))
    zoom_dt = to_naive_local(zoom_page_dt)
    now_naive = datetime.now()

    if zoom_dt is not None:
        if chosen_dt is None:
            chosen_dt = zoom_dt
        elif abs((now_naive - chosen_dt).total_seconds()) < 180 and abs((now_naive - zoom_dt).total_seconds()) > 300:
            chosen_dt = zoom_dt

    if chosen_dt is None:
        return "", ""
    return chosen_dt.strftime("%Y-%m-%d %H:%M"), chosen_dt.strftime("%Y-%m-%d")


def extract_date_prefix(date_str: str) -> str:
    """Extract YYYY-MM-DD from a date/datetime string for clean filenames."""
    m = re.search(r"(\d{4}-\d{2}-\d{2})", date_str or "")
    return m.group(1) if m else ""


def format_dated_base_name(title: str, date_prefix: str) -> str:
    """Prepend 'YYYY-MM-DD - ' to base filename if not already present."""
    clean_t = title.strip()
    if date_prefix and not clean_t.startswith(date_prefix):
        return f"{date_prefix} - {clean_t}"
    return clean_t


def extract_audio(video_path: Path, wav_path: Path, max_seconds: Optional[float] = None) -> None:
    """
    Extract clean 16 kHz mono WAV audio using ffmpeg with voice-clarity filtering
    (80 Hz high-pass rumble removal + dynamic loudness normalization for quiet speakers).
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
    ]
    if max_seconds is not None and max_seconds > 0:
        cmd.extend(["-t", f"{max_seconds:.3f}"])
    cmd.extend([
        "-vn",
        "-af",
        "highpass=f=80,dynaudnorm=f=150:g=15:p=0.95",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-loglevel",
        "error",
        str(wav_path),
    ])
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    result = subprocess.run(cmd, capture_output=True, text=True, creationflags=creationflags)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed:\n{result.stderr.strip()}")


def load_wav_float32(wav_path: Path):
    """Read 16 kHz mono 16-bit PCM WAV directly into a float32 NumPy array (bypasses PyAV)."""
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
            raise RuntimeError(
                f"Unexpected WAV format: ch={wf.getnchannels()}, "
                f"width={wf.getsampwidth()}, rate={wf.getframerate()}"
            )
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def open_video_safe(video_path: Path, temp_dir: Path):
    """Open video with OpenCV, handling non-ASCII Windows paths safely inside temp_dir."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        return cap, None

    cap.release()
    ascii_alias = temp_dir / f"input_video{video_path.suffix or '.mp4'}"
    try:
        os.link(video_path, ascii_alias)
    except OSError:
        shutil.copy2(video_path, ascii_alias)

    cap = cv2.VideoCapture(str(ascii_alias))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")
    return cap, ascii_alias