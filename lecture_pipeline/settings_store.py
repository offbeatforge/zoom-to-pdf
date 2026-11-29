"""Local settings persistence (gui_settings.json) and Windows DPAPI encrypted API key store."""

from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from .config import (
    API_KEYS_FILENAME,
    CONFIG_FILENAME,
    LLM_PROVIDER_ENV_VARS,
    LLM_PROVIDERS,
    get_writable_root,
)

_LEGACY_API_KEY_FIELD = "llm_api_key"
_DPAPI_ENTROPY = b"ZoomTranscriber::APIKeys::v1"
_DPAPI_MAGIC = b"ZTD1"
_PLAIN_FALLBACK_MAGIC = b"ZTP1"
_CRYPTPROTECT_UI_FORBIDDEN = 0x01


# --- Public paths ---

def get_settings_path() -> Path:
    """Return the settings file path under the writable project root (or %LOCALAPPDATA% fallback)."""
    return get_writable_root() / CONFIG_FILENAME


def get_api_keys_path(settings_path: Optional[Path] = None) -> Path:
    """Return the encrypted API keys file path alongside gui_settings.json."""
    if settings_path is not None:
        return settings_path.parent / API_KEYS_FILENAME
    return get_writable_root() / API_KEYS_FILENAME


# --- Windows DPAPI helpers (zero external dependencies) ---

class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _get_win32_dpapi_funcs() -> Tuple[Any, Any, Any]:
    """Load and configure 64-bit-safe signatures for CryptProtectData, CryptUnprotectData, LocalFree."""
    crypt32 = ctypes.windll.crypt32  # type: ignore[attr-defined]
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]

    crypt_protect = crypt32.CryptProtectData
    crypt_protect.argtypes = [
        ctypes.POINTER(_DATA_BLOB),  # pDataIn
        ctypes.wintypes.LPCWSTR,     # szDataDescr
        ctypes.POINTER(_DATA_BLOB),  # pOptionalEntropy
        ctypes.c_void_p,             # pvReserved
        ctypes.c_void_p,             # pPromptStruct
        ctypes.wintypes.DWORD,       # dwFlags
        ctypes.POINTER(_DATA_BLOB),  # pDataOut
    ]
    crypt_protect.restype = ctypes.wintypes.BOOL

    crypt_unprotect = crypt32.CryptUnprotectData
    crypt_unprotect.argtypes = [
        ctypes.POINTER(_DATA_BLOB),  # pDataIn
        ctypes.c_void_p,             # ppszDataDescr
        ctypes.POINTER(_DATA_BLOB),  # pOptionalEntropy
        ctypes.c_void_p,             # pvReserved
        ctypes.c_void_p,             # pPromptStruct
        ctypes.wintypes.DWORD,       # dwFlags
        ctypes.POINTER(_DATA_BLOB),  # pDataOut
    ]
    crypt_unprotect.restype = ctypes.wintypes.BOOL

    local_free = kernel32.LocalFree
    local_free.argtypes = [ctypes.c_void_p]
    local_free.restype = ctypes.c_void_p

    return crypt_protect, crypt_unprotect, local_free


def _make_blob(data: bytes) -> Tuple[_DATA_BLOB, Any]:
    buf = ctypes.create_string_buffer(data, len(data))
    blob = _DATA_BLOB(
        len(data),
        ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)),
    )
    return blob, buf


def dpapi_encrypt(plaintext: bytes) -> bytes:
    """Encrypt bytes bound to the current Windows user via DPAPI (CryptProtectData)."""
    if sys.platform != "win32":
        return _PLAIN_FALLBACK_MAGIC + base64.b64encode(plaintext)

    crypt_protect, _, local_free = _get_win32_dpapi_funcs()
    in_blob, _in_buf = _make_blob(plaintext)
    ent_blob, _ent_buf = _make_blob(_DPAPI_ENTROPY)
    out_blob = _DATA_BLOB()

    ok = crypt_protect(
        ctypes.byref(in_blob),
        "ZoomTranscriber API Keys",
        ctypes.byref(ent_blob),
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise ctypes.WinError()  # type: ignore[attr-defined]
    try:
        encrypted = ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            local_free(out_blob.pbData)
    return _DPAPI_MAGIC + encrypted


def dpapi_decrypt(ciphertext: bytes) -> bytes:
    """Decrypt bytes previously encrypted by dpapi_encrypt for the current Windows user."""
    if not ciphertext:
        return b""
    if ciphertext.startswith(_PLAIN_FALLBACK_MAGIC):
        if sys.platform == "win32":
            raise ValueError("Refusing non-DPAPI fallback blob on Windows.")
        return base64.b64decode(ciphertext[len(_PLAIN_FALLBACK_MAGIC):])

    if not ciphertext.startswith(_DPAPI_MAGIC):
        raise ValueError("Unrecognized encrypted key store format.")
    if sys.platform != "win32":
        raise RuntimeError("Windows DPAPI blob cannot be decrypted on this platform.")

    raw_blob = ciphertext[len(_DPAPI_MAGIC):]
    _, crypt_unprotect, local_free = _get_win32_dpapi_funcs()
    in_blob, _in_buf = _make_blob(raw_blob)
    ent_blob, _ent_buf = _make_blob(_DPAPI_ENTROPY)
    out_blob = _DATA_BLOB()

    ok = crypt_unprotect(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(ent_blob),
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise ctypes.WinError()  # type: ignore[attr-defined]
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            local_free(out_blob.pbData)


# --- Internal encrypted store I/O ---

def _normalize_provider(settings: Optional[Dict[str, Any]], provider: str = "") -> str:
    """Resolve provider code ('gemini', 'groq', 'openrouter') from explicit arg or settings."""
    raw = (provider or "").strip()
    if raw:
        low = raw.lower()
        if low in LLM_PROVIDER_ENV_VARS:
            return low
        if low == "none":
            return ""
        cfg = LLM_PROVIDERS.get(raw)
        if isinstance(cfg, dict):
            code = str(cfg.get("code") or "").strip().lower()
            return code if code in LLM_PROVIDER_ENV_VARS else ""
        return ""

    if isinstance(settings, dict):
        label = str(settings.get("llm_provider") or "").strip()
        if label:
            low = label.lower()
            if low in LLM_PROVIDER_ENV_VARS:
                return low
            cfg = LLM_PROVIDERS.get(label)
            if isinstance(cfg, dict):
                code = str(cfg.get("code") or "").strip().lower()
                return code if code in LLM_PROVIDER_ENV_VARS else ""
    return ""


def _load_key_vault(keys_path: Optional[Path] = None) -> Dict[str, str]:
    target = keys_path or get_api_keys_path()
    try:
        if not target.exists():
            return {}
        raw = target.read_bytes()
        if not raw:
            return {}
        decrypted = dpapi_decrypt(raw)
        data = json.loads(decrypted.decode("utf-8"))
        if isinstance(data, dict):
            return {
                str(k).strip().lower(): str(v).strip()
                for k, v in data.items()
                if str(k).strip().lower() in LLM_PROVIDER_ENV_VARS and str(v or "").strip()
            }
    except Exception:
        pass
    return {}


def _save_key_vault(vault: Dict[str, str], keys_path: Optional[Path] = None) -> bool:
    target = keys_path or get_api_keys_path()
    cleaned = {
        str(k).strip().lower(): str(v).strip()
        for k, v in vault.items()
        if str(k).strip().lower() in LLM_PROVIDER_ENV_VARS and str(v or "").strip()
    }
    try:
        if not cleaned:
            if target.exists():
                target.unlink()
            return True
        target.parent.mkdir(parents=True, exist_ok=True)
        payload_bytes = json.dumps(cleaned, ensure_ascii=False, sort_keys=True).encode("utf-8")
        encrypted = dpapi_encrypt(payload_bytes)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_bytes(encrypted)
        if sys.platform != "win32":
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
        tmp.replace(target)
        return True
    except Exception:
        return False


# --- Load / save settings (with one-time legacy plaintext key migration) ---

def load_settings(path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Load the GUI settings JSON. Returns {} if missing or unreadable.
    Automatically migrates any legacy plaintext 'llm_api_key' field into the
    DPAPI-encrypted key store and removes the plaintext key from JSON immediately.
    """
    target = path or get_settings_path()
    try:
        if target.exists():
            data = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if _LEGACY_API_KEY_FIELD in data:
                    legacy_key = str(data.pop(_LEGACY_API_KEY_FIELD) or "").strip()
                    if legacy_key:
                        prov = _normalize_provider(data, "") or "gemini"
                        keys_target = get_api_keys_path(target)
                        vault = _load_key_vault(keys_target)
                        if not vault.get(prov):
                            vault[prov] = legacy_key
                            _save_key_vault(vault, keys_target)
                    save_settings(data, path=target)
                return data
    except Exception:
        pass
    return {}


def save_settings(payload: Dict[str, Any], path: Optional[Path] = None) -> bool:
    """Save the GUI settings JSON atomically (never writes plaintext API keys). Returns True on success."""
    target = path or get_settings_path()
    clean_payload = dict(payload)
    clean_payload.pop(_LEGACY_API_KEY_FIELD, None)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(clean_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
        return True
    except Exception:
        return False


# --- Public API key storage interface (per-provider DPAPI vault) ---

def get_api_key(
    settings: Dict[str, Any],
    provider: str = "",
    *,
    keys_path: Optional[Path] = None,
) -> str:
    """Return the stored API key for the given provider from the encrypted DPAPI vault."""
    prov = _normalize_provider(settings, provider)
    if not prov:
        return ""
    vault = _load_key_vault(keys_path)
    return vault.get(prov, "")


def set_api_key(
    settings: Dict[str, Any],
    provider: str,
    key: str,
    *,
    keys_path: Optional[Path] = None,
) -> None:
    """Store (or remove if empty) a provider's API key in the encrypted DPAPI vault."""
    if isinstance(settings, dict):
        settings.pop(_LEGACY_API_KEY_FIELD, None)
    prov = _normalize_provider(settings, provider)
    if not prov:
        return
    cleaned = (key or "").strip()
    vault = _load_key_vault(keys_path)
    if cleaned:
        vault[prov] = cleaned
    else:
        vault.pop(prov, None)
    _save_key_vault(vault, keys_path)


def clear_api_key(
    settings: Dict[str, Any],
    provider: str = "",
    *,
    keys_path: Optional[Path] = None,
) -> None:
    """Remove the stored API key for the given provider from the encrypted DPAPI vault."""
    if isinstance(settings, dict):
        settings.pop(_LEGACY_API_KEY_FIELD, None)
    prov = _normalize_provider(settings, provider)
    if not prov:
        return
    vault = _load_key_vault(keys_path)
    if prov in vault:
        vault.pop(prov, None)
        _save_key_vault(vault, keys_path)


# --- Environment variable lookup & GUI status helpers ---

def get_env_api_key(provider: str) -> Tuple[str, str]:
    """Return (api_key, env_var_name) from process environment variables for the provider."""
    prov = _normalize_provider(None, provider)
    if not prov:
        return "", ""
    primary_var = LLM_PROVIDER_ENV_VARS.get(prov, "")
    if primary_var:
        val = (os.environ.get(primary_var) or "").strip()
        if val:
            return val, primary_var
    if prov == "gemini":
        val = (os.environ.get("GOOGLE_API_KEY") or "").strip()
        if val:
            return val, "GOOGLE_API_KEY"
    return "", ""


def has_env_api_key(provider: str) -> bool:
    """Return True if a non-empty environment variable key is configured for the provider."""
    val, _ = get_env_api_key(provider)
    return bool(val)


def get_api_key_status(
    settings: Dict[str, Any],
    provider: str = "",
    *,
    keys_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Return non-sensitive status metadata for the provider's API key (never exposes the key itself).
    Priority: 1) DPAPI stored key ('stored'), 2) environment variable ('env'), 3) not set ('none').
    """
    prov = _normalize_provider(settings, provider)
    if not prov:
        return {
            "provider": "",
            "source": "none",
            "has_stored": False,
            "has_env": False,
            "env_var": "",
            "label": "Disabled",
        }

    stored_key = get_api_key(settings, prov, keys_path=keys_path)
    env_key, env_var = get_env_api_key(prov)
    has_stored = bool(stored_key)
    has_env = bool(env_key)

    if has_stored:
        source = "stored"
        label = "Saved in Windows protected storage"
    elif has_env:
        source = "env"
        label = f"Using environment variable ({env_var})"
    else:
        source = "none"
        label = "Not set"

    return {
        "provider": prov,
        "source": source,
        "has_stored": has_stored,
        "has_env": has_env,
        "env_var": env_var,
        "label": label,
    }


# --- Log & error secret sanitizer ---

_SECRET_PATTERNS = (
    (re.compile(r"([?&](?:api_)?key=)[^&\s\"'<>]+", re.IGNORECASE), r"\1***"),
    (re.compile(r"(authorization\s*[:=]\s*bearer\s+)[^\s\"',;]+", re.IGNORECASE), r"\1***"),
    (re.compile(r"(bearer\s+)[A-Za-z0-9._\-]{12,}", re.IGNORECASE), r"\1***"),
    (re.compile(r"(x-goog-api-key\s*[:=]\s*)[^\s\"',;]+", re.IGNORECASE), r"\1***"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "***"),
    (re.compile(r"\bgsk_[0-9A-Za-z\-_]{16,}\b"), "***"),
    (re.compile(r"\bsk-or-v1-[0-9A-Za-z\-_]{16,}\b"), "***"),
    (re.compile(r"\bsk-[0-9A-Za-z\-_]{20,}\b"), "***"),
)


def mask_secret(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Mask API keys, query parameters (?key=...), and auth headers in log or error strings."""
    if not text:
        return ""
    out = str(text)
    for secret in extra_secrets:
        s = (secret or "").strip()
        if len(s) >= 6 and s in out:
            out = out.replace(s, "***")
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    return out
