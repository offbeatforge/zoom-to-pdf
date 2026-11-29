"""Central configuration, constants, and preset profiles."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Dict, Optional


def get_project_root() -> Path:
    """Return the root directory containing scripts, gui_settings.json, and .work."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_resource_root() -> Path:
    """Return read-only resource directory (PyInstaller _MEIPASS bundle or project root)."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_writable_root() -> Path:
    """
    Return a writable directory for gui_settings.json and .work.
    Falls back to %LOCALAPPDATA%\\ZoomTranscriber if the project root is read-only
    (e.g. installed under Program Files).
    """
    root = get_project_root()
    try:
        probe = root / ".write_probe"
        probe.write_text("x", encoding="utf-8")
        probe.unlink()
        return root
    except OSError:
        pass

    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        fallback = (
            Path(local) / "ZoomTranscriber"
            if local
            else Path.home() / "AppData" / "Local" / "ZoomTranscriber"
        )
    else:
        fallback = Path.home() / ".zoom_transcriber"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def format_ts(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


CDP_ENDPOINT = "http://127.0.0.1:9222"

DEFAULT_ZOOM_LOGIN_URL = "https://ariel-ac-il.zoom.us/"


def get_browser_profile_dir() -> Path:
    """Return the persistent browser profile directory for Zoom/SSO cookies (independent of personal Chrome)."""
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            base = Path(local_app_data) / "ZoomTranscriber" / "ChromeProfile"
        else:
            base = Path.home() / "AppData" / "Local" / "ZoomTranscriber" / "ChromeProfile"
    else:
        base = Path.home() / ".zoom_transcriber" / "chrome_profile"
    base.mkdir(parents=True, exist_ok=True)
    return base


CONFIG_FILENAME = "gui_settings.json"
API_KEYS_FILENAME = "api_keys.dpapi"
DEFAULT_CAMERA_FILTER_LEVEL = 50

CAMERA_FILTER_MODES: Dict[str, int] = {
    "Balanced (Recommended — hides webcams, keeps video clips)": 50,
    "Strict (Maximum webcam removal, tighter face & blur check)": 100,
    "Off (Disabled — keep all frames)": 0,
}


def camera_filter_level_to_mode(level: float) -> str:
    """Map any legacy numeric filter level (0..100) to the nearest 3-mode GUI preset."""
    labels = list(CAMERA_FILTER_MODES.keys())
    try:
        lvl = float(level)
    except (TypeError, ValueError):
        return labels[0]
    if lvl <= 0.0:
        return labels[2]
    if lvl >= 75.0:
        return labels[1]
    return labels[0]


TRANSCRIPTION_METHODS: Dict[str, str] = {
    "Hybrid: Zoom VTT Speakers + Whisper Text (Best quality — recommended)": "hybrid",
    "Local Whisper GPU (High accuracy, no VTT speaker labels)": "whisper",
    "Zoom Cloud Transcript VTT (Fast, no GPU — auto-fallback to Whisper)": "vtt",
}

METHOD_POSTFIXES: Dict[str, str] = {
    "hybrid": "Hybrid",
    "whisper": "Whisper GPU",
    "vtt": "Zoom VTT",
}

WHISPER_MODELS: Dict[str, str] = {
    "large-v3 (Maximum accuracy — recommended)": "large-v3",
    "large-v3-turbo (Fast & accurate, slightly lower quality)": "large-v3-turbo",
    "distil-large-v3 (English-only, ultra-fast)": "distil-large-v3",
}

LANGUAGE_OPTIONS: Dict[str, Optional[str]] = {
    "Auto-detect": None,
    "English (en)": "en",
    "Hebrew (he)": "he",
    "Russian (ru)": "ru",
}

GPU_PROFILES: Dict[str, Dict[str, str]] = {
    "Balanced (Recommended — moderate GPU load)": {
        "device": "cuda",
        "compute_type": "int8_float16",
        "beam_size": "3",
        "batch_size": "8",
        "gpu_throttle_ms": "35",
    },
    "Full Speed (Max GPU utilization)": {
        "device": "cuda",
        "compute_type": "int8_float16",
        "beam_size": "5",
        "batch_size": "12",
        "gpu_throttle_ms": "0",
    },
    "Cool / Quiet (Low GPU heat & power)": {
        "device": "cuda",
        "compute_type": "int8",
        "beam_size": "2",
        "batch_size": "4",
        "gpu_throttle_ms": "120",
    },
    "CPU Only (0% GPU load, slower)": {
        "device": "cpu",
        "compute_type": "int8",
        "beam_size": "2",
        "batch_size": "4",
        "gpu_throttle_ms": "0",
    },
}

VIDEO_QUALITY_PROFILES: Dict[str, Dict[str, str]] = {
    "Original (Best quality, no re-encode)": {
        "mode": "copy",
        "height": "0",
        "cq": "0",
        "crf": "0",
    },
    "Compact 720p (Balanced size & clarity)": {
        "mode": "transcode",
        "height": "720",
        "cq": "26",
        "crf": "24",
    },
    "Economy 480p (Minimum disk space)": {
        "mode": "transcode",
        "height": "480",
        "cq": "29",
        "crf": "27",
    },
}

AUDIO_QUALITY_PROFILES: Dict[str, Dict[str, str]] = {
    "Original (Copy audio stream)": {
        "mode": "copy",
        "bitrate": "",
        "channels": "",
    },
    "Voice Standard (AAC 96 kbps)": {
        "mode": "aac",
        "bitrate": "96k",
        "channels": "2",
    },
    "Voice Compact (AAC 48 kbps mono)": {
        "mode": "aac",
        "bitrate": "48k",
        "channels": "1",
    },
}

LLM_PROVIDER_ENV_VARS: Dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}

LLM_KEY_URLS: Dict[str, str] = {
    "gemini": "https://aistudio.google.com/apikey",
    "groq": "https://console.groq.com/keys",
    "openrouter": "https://openrouter.ai/keys",
}

LLM_KEY_HINTS: Dict[str, str] = {
    "gemini": "1. Sign in with Google at aistudio.google.com  2. Click 'Create API key'  3. Copy key (AIza...) and paste here.",
    "groq": "1. Sign in at console.groq.com  2. Open API Keys -> 'Create API Key'  3. Copy key (gsk_...) and paste here.",
    "openrouter": "1. Sign in at openrouter.ai  2. Open Keys -> 'Create Key'  3. Copy key (sk-or-...) and paste here.",
}

LLM_PROVIDERS: Dict[str, Dict[str, str]] = {
    "Disabled (No LLM proofreading)": {
        "code": "none",
        "model": "",
        "env_var": "",
        "label": "",
        "key_url": "",
        "key_hint": "",
    },
    "Google Gemini 3.5 Flash (Free API — Slides Vision + Text — recommended)": {
        "code": "gemini",
        "model": "gemini-3.5-flash",
        "env_var": "GEMINI_API_KEY",
        "label": "Gemini 3.5 Flash",
        "key_url": LLM_KEY_URLS["gemini"],
        "key_hint": LLM_KEY_HINTS["gemini"],
    },
    "Groq Llama 3.3 70B (Free API — Ultra-fast text)": {
        "code": "groq",
        "model": "llama-3.3-70b-versatile",
        "env_var": "GROQ_API_KEY",
        "label": "Groq Llama 3.3 70B",
        "key_url": LLM_KEY_URLS["groq"],
        "key_hint": LLM_KEY_HINTS["groq"],
    },
    "OpenRouter (Free models)": {
        "code": "openrouter",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
        "env_var": "OPENROUTER_API_KEY",
        "label": "OpenRouter",
        "key_url": LLM_KEY_URLS["openrouter"],
        "key_hint": LLM_KEY_HINTS["openrouter"],
    },
}

DEFAULT_LLM_MODELS: Dict[str, str] = {
    "gemini": "gemini-3.5-flash",
    "groq": "llama-3.3-70b-versatile",
    "openrouter": "meta-llama/llama-3.3-70b-instruct:free",
}

ZOOM_TITLE_TAILS = [
    r"\s*[-–—]\s*Shared screen with speaker view\s*$",
    r"\s*[-–—]\s*Shared screen with gallery view\s*$",
    r"\s*[-–—]\s*Shared screen\s*$",
    r"\s*[-–—]\s*Speaker view\s*$",
    r"\s*[-–—]\s*Gallery view\s*$",
    r"\s*[-–—]\s*Совместно используемый экран с видом докладчика\s*$",
    r"\s*[-–—]\s*Совместно используемый экран с видом галереи\s*$",
    r"\s*[-–—]\s*Совместно используемый экран\s*$",
    r"\s*[-–—]\s*Zoom\s*$",
]

SPEAKER_PREFIX_RE = re.compile(r"^(\[Video Audio\]|[^:\n]{1,48}):\s*(.*)$", re.DOTALL)
AUDIO_SHARED_RE = re.compile(r"^Audio\s+shared\s+by\s+[^:]+:\s*(.*)$", re.IGNORECASE | re.DOTALL)
HEBREW_CHAR_RE = re.compile(r"[\u0590-\u05FF]")
HEBREW_SPAN_RE = re.compile(
    r"[\u0590-\u05FF][\u0590-\u05FF\s'\"׳״\-]*[\u0590-\u05FF]|[\u0590-\u05FF]"
)
