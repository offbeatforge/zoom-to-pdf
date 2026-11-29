"""Optional free-tier LLM transcript proofreading (Google Gemini, Groq, OpenRouter) with slide glossary support."""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import (
    DEFAULT_LLM_MODELS,
    LLM_KEY_URLS,
    LLM_PROVIDER_ENV_VARS,
    SPEAKER_PREFIX_RE,
)
from .models import Keyframe, TranscriptSegment
from .settings_store import mask_secret

LogFn = Callable[[str], None]

_HTTP_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def resolve_llm_api_key(provider: str, explicit_key: Optional[str] = None) -> str:
    """Resolve API key with strict priority: explicit/DPAPI key -> provider env var -> GOOGLE_API_KEY (Gemini)."""
    cleaned = (explicit_key or "").strip()
    if cleaned:
        return cleaned
    prov = (provider or "").strip().lower()
    env_name = LLM_PROVIDER_ENV_VARS.get(prov, "")
    if env_name:
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val
    if prov == "gemini":
        return (os.environ.get("GOOGLE_API_KEY") or "").strip()
    return ""


def _validate_api_key_format(api_key: str) -> Optional[str]:
    """Return a human-readable error message if api_key contains non-ASCII or placeholder text."""
    if not api_key:
        return "API key is empty."
    if any(ord(ch) <= 32 or ord(ch) >= 127 for ch in api_key):
        return (
            "API key contains non-ASCII or whitespace characters (for example, a Russian placeholder "
            "instead of a real Latin/ASCII key)."
        )
    if api_key.upper().startswith(("YOUR_", "PASTE_", "INSERT_")) or len(api_key) < 12:
        return "API key looks like a placeholder rather than a valid provider key."
    return None


def _split_speaker_and_body(text: str) -> Tuple[str, str]:
    m = SPEAKER_PREFIX_RE.match(text.strip())
    if not m:
        return "", text.strip()
    return m.group(1).strip(), m.group(2).strip()


def _collect_speaker_names(segments: Sequence[TranscriptSegment]) -> List[str]:
    seen = set()
    names: List[str] = []
    for seg in segments:
        spk, _ = _split_speaker_and_body(seg.text)
        if not spk or spk.startswith("["):
            continue
        low = spk.lower()
        if low not in seen:
            seen.add(low)
            names.append(spk)
    return names


def _extract_json_payload(raw_text: str) -> Any:
    """Parse JSON object/array from an LLM response, stripping optional markdown fences."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise ValueError("Empty LLM response")
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    m_obj = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m_obj:
        return json.loads(m_obj.group(0))
    m_arr = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    if m_arr:
        return json.loads(m_arr.group(0))
    raise ValueError("Could not parse JSON from LLM response")


def _http_get_json(
    url: str,
    headers: Dict[str, str],
    timeout_sec: int = 25,
    secrets: Sequence[str] = (),
) -> Dict[str, Any]:
    req_headers = {
        "Accept": "application/json",
        "User-Agent": _HTTP_USER_AGENT,
        **headers,
    }
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        safe_msg = mask_secret(f"HTTP {exc.code}: {err_body or exc.reason}", secrets)
        raise RuntimeError(safe_msg) from None
    except urllib.error.URLError as exc:
        safe_msg = mask_secret(f"Network error: {exc.reason}", secrets)
        raise RuntimeError(safe_msg) from None
    except Exception as exc:
        safe_msg = mask_secret(str(exc), secrets)
        raise RuntimeError(safe_msg) from None


def _http_post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout_sec: int = 120,
    max_retries: int = 3,
    secrets: Sequence[str] = (),
) -> Dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": _HTTP_USER_AGENT,
        **headers,
    }

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            safe_detail = mask_secret(err_body or str(exc.reason), secrets)
            last_err = RuntimeError(f"HTTP {exc.code}: {safe_detail}")
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                # Honor Retry-After or Gemini 'Please retry in X.Xs' hint on 429 rate-limit responses
                wait_sec = 2.5 * (attempt + 1)
                if exc.code == 429:
                    m_retry = re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)\s*s", err_body, flags=re.IGNORECASE)
                    if m_retry:
                        wait_sec = min(45.0, max(5.0, float(m_retry.group(1)) + 1.5))
                    else:
                        wait_sec = 15.0 * (attempt + 1)
                time.sleep(wait_sec)
                continue
            raise last_err from None
        except urllib.error.URLError as exc:
            safe_detail = mask_secret(str(exc.reason), secrets)
            last_err = RuntimeError(f"Network error: {safe_detail}")
            if attempt < max_retries - 1:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise last_err from None
        except TimeoutError as exc:
            last_err = TimeoutError(mask_secret(str(exc) or "Request timed out", secrets))
            if attempt < max_retries - 1:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise last_err from None
        except Exception as exc:
            last_err = RuntimeError(mask_secret(str(exc), secrets))
            if attempt < max_retries - 1:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise last_err from None

    assert last_err is not None
    raise last_err


def validate_api_key_live(
    provider: str,
    api_key: Optional[str] = None,
    timeout_sec: int = 10,
) -> Tuple[bool, str]:
    """
    Verify an LLM API key via a lightweight, zero-token GET request.
    Returns (is_valid, human_readable_message) with all secrets masked.
    """
    prov = (provider or "").strip().lower()
    if not prov or prov == "none":
        return False, "No LLM provider selected."

    resolved = resolve_llm_api_key(prov, api_key)
    fmt_err = _validate_api_key_format(resolved)
    if fmt_err:
        return False, fmt_err

    if prov == "gemini":
        url = "https://generativelanguage.googleapis.com/v1beta/models"
        headers = {"x-goog-api-key": resolved}
    elif prov == "groq":
        url = "https://api.groq.com/openai/v1/models"
        headers = {"Authorization": f"Bearer {resolved}"}
    elif prov == "openrouter":
        url = "https://openrouter.ai/api/v1/auth/key"
        headers = {"Authorization": f"Bearer {resolved}"}
    else:
        return False, f"Unsupported LLM provider: {provider}"

    try:
        data = _http_get_json(url, headers=headers, timeout_sec=timeout_sec, secrets=(resolved,))
        if prov == "gemini":
            models = data.get("models")
            if isinstance(models, list) and models:
                return True, f"Valid Gemini key ({len(models)} models available)."
            return True, "Valid Gemini key."
        if prov == "groq":
            models = data.get("data")
            if isinstance(models, list) and models:
                return True, f"Valid Groq key ({len(models)} models available)."
            return True, "Valid Groq key."
        if prov == "openrouter":
            info = data.get("data")
            if isinstance(info, dict):
                return True, "Valid OpenRouter key."
            return False, "Unexpected OpenRouter response."
    except RuntimeError as exc:
        msg = mask_secret(str(exc), (resolved,))
        low = msg.lower()
        if any(tok in low for tok in ("http 401", "http 403", "api_key_invalid", "invalid api key", "unauthorized")):
            return False, "Invalid or unauthorized API key."
        if "http 400" in low and "key" in low:
            return False, "Invalid API key."
        if "http 429" in low:
            return True, "API key is valid (provider rate limit currently active)."
        return False, msg.splitlines()[0][:180]
    except Exception as exc:
        return False, mask_secret(str(exc), (resolved,)).splitlines()[0][:180]

    return False, "Could not verify API key."


def _discover_fallback_models(provider: str, api_key: str, exclude_model: str) -> List[str]:
    """Query the provider's live /models endpoint to find active text-only models if the default ID fails."""
    prov = provider.strip().lower()
    ex_low = exclude_model.strip().lower()
    try:
        if prov == "gemini":
            data = _http_get_json(
                "https://generativelanguage.googleapis.com/v1beta/models",
                headers={"x-goog-api-key": api_key},
                secrets=(api_key,),
            )
            models = data.get("models") or []
            scored: List[Tuple[int, str]] = []
            for m in models:
                if not isinstance(m, dict):
                    continue
                methods = m.get("supportedGenerationMethods") or []
                if "generateContent" not in methods:
                    continue
                raw_name = str(m.get("name") or "")
                short_name = raw_name.removeprefix("models/").strip()
                low = short_name.lower()
                if not short_name or low == ex_low:
                    continue
                # Exclude image-generation, TTS, audio, robotics, and embedding models (which have 0 free-tier text quota or wrong modality)
                if any(
                    bad in low
                    for bad in ("image", "embedding", "imagen", "veo", "aqa", "tts", "audio", "robotics", "computer-use")
                ):
                    continue
                score = 0
                if "2.5-flash" in low and "lite" not in low:
                    score += 50
                elif "flash" in low and "lite" not in low:
                    score += 35
                elif "flash" in low:
                    score += 25
                if "pro" in low:
                    score += 15
                if "latest" in low:
                    score += 5
                scored.append((score, short_name))
            scored.sort(key=lambda x: (-x[0], x[1]))
            return [name for _, name in scored[:5]]

        if prov == "groq":
            data = _http_get_json(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
                secrets=(api_key,),
            )
            items = data.get("data") or []
            scored = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                if item.get("active") is False:
                    continue
                mid = str(item.get("id") or "").strip()
                low = mid.lower()
                if not mid or low == ex_low:
                    continue
                if any(bad in low for bad in ("whisper", "guard", "tts", "orpheus", "embed", "rerank", "vision-preview")):
                    continue
                score = 0
                if "70b" in low or "120b" in low:
                    score += 40
                elif "32b" in low or "24b" in low or "17b" in low:
                    score += 30
                elif "8b" in low or "9b" in low:
                    score += 15
                if "llama" in low or "qwen" in low or "gpt-oss" in low:
                    score += 20
                if "versatile" in low or "instruct" in low:
                    score += 10
                scored.append((score, mid))
            scored.sort(key=lambda x: (-x[0], x[1]))
            return [name for _, name in scored[:5]]

        if prov == "openrouter":
            data = _http_get_json(
                "https://openrouter.ai/api/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
                secrets=(api_key,),
            )
            items = data.get("data") or []
            scored = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                mid = str(item.get("id") or "").strip()
                low = mid.lower()
                if not mid or low == ex_low or ":free" not in low:
                    continue
                score = 20 if ("70b" in low or "llama" in low or "qwen" in low or "gemini" in low) else 5
                scored.append((score, mid))
            scored.sort(key=lambda x: (-x[0], x[1]))
            return [name for _, name in scored[:5]]
    except Exception:
        return []
    return []


def _call_gemini_api(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    image_paths: Optional[Sequence[Path]] = None,
    expect_json: bool = True,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    parts: List[Dict[str, Any]] = [{"text": user_prompt}]

    if image_paths:
        for img_p in image_paths:
            if not img_p.exists():
                continue
            try:
                b64 = base64.b64encode(img_p.read_bytes()).decode("ascii")
                mime = "image/png" if img_p.suffix.lower() == ".png" else "image/jpeg"
                parts.append({"inline_data": {"mime_type": mime, "data": b64}})
            except Exception:
                continue

    gen_cfg: Dict[str, Any] = {
        "temperature": 0.1,
    }
    if expect_json:
        gen_cfg["response_mime_type"] = "application/json"
    if "2.5" in model and "image" not in model:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

    payload: Dict[str, Any] = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen_cfg,
    }
    data = _http_post_json(
        url,
        payload,
        headers={"x-goog-api-key": api_key},
        secrets=(api_key,),
    )
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(mask_secret(f"Gemini returned no candidates: {str(data)[:300]}", (api_key,)))
    c_parts = ((candidates[0].get("content") or {}).get("parts")) or []
    texts = [str(p.get("text") or "") for p in c_parts if p.get("text")]
    return "\n".join(texts).strip()


def _call_openai_compatible_api(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    extra_headers: Optional[Dict[str, str]] = None,
    expect_json: bool = True,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        **(extra_headers or {}),
    }
    payload: Dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if expect_json:
        payload["response_format"] = {"type": "json_object"}

    try:
        data = _http_post_json(base_url, payload, headers=headers, secrets=(api_key,))
    except RuntimeError as exc:
        if expect_json and "response_format" in str(exc).lower():
            payload.pop("response_format", None)
            data = _http_post_json(base_url, payload, headers=headers, secrets=(api_key,))
        else:
            raise

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(mask_secret(f"LLM API returned no choices: {str(data)[:300]}", (api_key,)))
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "").strip()


def _invoke_llm(
    provider: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    image_paths: Optional[Sequence[Path]] = None,
    expect_json: bool = True,
) -> str:
    prov = provider.strip().lower()
    if prov == "gemini":
        return _call_gemini_api(
            api_key=api_key,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_paths=image_paths,
            expect_json=expect_json,
        )
    if prov == "groq":
        return _call_openai_compatible_api(
            base_url="https://api.groq.com/openai/v1/chat/completions",
            api_key=api_key,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            expect_json=expect_json,
        )
    if prov == "openrouter":
        return _call_openai_compatible_api(
            base_url="https://openrouter.ai/api/v1/chat/completions",
            api_key=api_key,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            extra_headers={
                "HTTP-Referer": "https://ariel.ac.il",
                "X-Title": "Ariel University Lecture Transcriber",
            },
            expect_json=expect_json,
        )
    raise ValueError(f"Unsupported LLM provider: {provider}")


def _is_model_unavailable_error(exc: Exception) -> bool:
    """Switch models ONLY for a genuinely-missing model ID (404 / retired).
    A hard-capped zero quota (HTTP 429 with 'limit: 0') also counts as unavailable.
    Transient errors — 503 overload, plain 429 quota-exceeded, timeouts — do NOT
    switch models; batches stay on the primary model and fail fast to the
    keep-original path."""
    if isinstance(exc, TimeoutError):
        return False
    msg = str(exc).lower()
    if "timed out" in msg or "timeout" in msg:
        return False
    # Transient overload / generic unavailable — never a reason to switch.
    if "http 503" in msg or "high demand" in msg or "try again later" in msg:
        return False
    if '"status": "unavailable"' in msg or "status: unavailable" in msg:
        return False
    # 429: switch only when free tier is hard-capped to zero for this model.
    if "http 429" in msg:
        return "limit: 0" in msg
    return any(
        tok in msg
        for tok in (
            "http 404",
            "model_not_found",
            "not_found",
            "does not exist",
            "no longer available",
            "decommissioned",
            "is not supported for generatecontent",
        )
    )


def _sample_keyframe_images(keyframes: Sequence[Keyframe], max_images: int = 12) -> List[Path]:
    imgs = [kf.image_path for kf in keyframes if kf.image_path is not None and kf.image_path.exists()]
    if len(imgs) <= max_images:
        return imgs
    step = len(imgs) / float(max_images)
    return [imgs[int(i * step)] for i in range(max_images)]


def _extract_visual_glossary_from_slides(
    provider: str,
    api_key: str,
    model: str,
    keyframes: Sequence[Keyframe],
    lecture_title: str,
) -> str:
    if provider.strip().lower() != "gemini":
        return ""
    sampled = _sample_keyframe_images(keyframes, max_images=12)
    if not sampled:
        return ""

    sys_prompt = (
        "You extract accurate academic terminology, software/website names, proper nouns, "
        "authors, formulas, and key concepts visible on university lecture slides. "
        "Return plain concise bullet points only. Do not invent anything not visible on the slides."
    )
    user_prompt = (
        f"Lecture title: {lecture_title or 'University Lecture'}.\n"
        "List all distinct technical terms, domain names, platform names, people's names, "
        "and key concepts shown in these lecture slide screenshots so speech-to-text errors can be fixed."
    )
    try:
        return _invoke_llm(
            provider="gemini",
            api_key=api_key,
            model=model,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            image_paths=sampled,
            expect_json=False,
        )
    except Exception:
        return ""


def _is_safe_correction(original_body: str, candidate_body: str) -> bool:
    orig = " ".join(original_body.split()).strip()
    cand = " ".join(candidate_body.split()).strip()
    if not orig:
        return True
    if not cand:
        return False
    ratio = len(cand) / float(max(1, len(orig)))
    if len(orig) >= 12 and (ratio < 0.55 or ratio > 1.65):
        return False
    if len(orig) < 12 and (ratio < 0.35 or ratio > 2.5):
        return False
    return True


_ACRONYM_WHITELIST = frozenset({
    "I", "OK", "AI", "UK", "US", "USA", "EU", "UN", "NATO", "NGO", "PTSD",
    "AJC", "ADL", "TV", "GDP", "BA", "MA", "PHD", "PDF", "SMS", "CEO", "DC",
    "ID", "PR", "HR", "QA", "OS", "UI", "API", "URL", "VTT", "GPU", "CPU",
    "LLM", "CIA", "FBI", "NASA", "IMF", "WHO", "IRS", "LLC", "INC", "IDF",
    "VC", "PE", "IPO", "MBA", "JD", "MD", "SQL", "RGB", "HTML", "CSS",
    "JSON", "XML", "HTTP", "HTTPS", "FTP", "TCP", "UDP", "GPS", "USB",
})

_COMMON_SHORT_CAPS_WORDS = frozenset({
    "YOU", "SO", "AM", "MY", "IS", "IT", "THE", "AND", "FOR", "NOT", "ARE",
    "ALL", "NOW", "CAN", "YES", "NO", "IN", "ON", "AT", "TO", "OF", "BY",
    "OR", "BE", "DO", "GO", "WE", "HE", "SHE", "ME", "AN", "AS", "IF", "UP",
    "BUT", "WAS", "HAS", "HAD", "HER", "HIM", "OUR", "OUT", "ONE", "TWO",
    "WHY", "HOW", "WHAT", "WHEN", "THEN", "THEM", "THEY", "WILL", "JUST",
    "LIKE", "SOME", "MORE", "MOST", "VERY", "MUCH", "MANY", "ONLY", "SAME",
    "ALSO", "INTO", "OVER", "FROM", "WITH", "HAVE", "BEEN", "WERE", "COULD",
    "WOULD", "SHOULD", "THAT", "THIS", "THESE", "THOSE", "END",
})


def _caps_letters(tok: str) -> str:
    return re.sub(r"[^A-Za-z]", "", tok)


def _normalize_all_caps_words(text: str) -> str:
    """Normalize accidental ALL-CAPS (VTT/ASR/LLM) into natural sentence case
    while preserving real acronyms and sentence-initial capitalization.

    Triggers if either:
      - two or more suspicious CAPS tokens (>=4 letters, not whitelisted); or
      - at least one short CAPS token from _COMMON_SHORT_CAPS_WORDS
        (single such word is treated as noise, even mid-sentence).
    Whitelisted acronyms and normal words are left untouched.
    """
    if not text:
        return text

    tokens = text.split(" ")
    suspicious_total = 0
    suspicious_common = 0
    for tok in tokens:
        letters = _caps_letters(tok)
        if not letters or not letters.isupper():
            continue
        if letters in _ACRONYM_WHITELIST:
            continue
        if len(letters) >= 4:
            suspicious_total += 1
        elif len(letters) >= 2 and letters in _COMMON_SHORT_CAPS_WORDS:
            suspicious_total += 1
            suspicious_common += 1

    if suspicious_total < 2 and suspicious_common < 1:
        return text

    out_tokens: List[str] = []
    at_sentence_start = True
    for tok in tokens:
        letters = _caps_letters(tok)
        if letters and letters.isupper() and letters not in _ACRONYM_WHITELIST:
            low = tok.lower()
            if at_sentence_start:
                low = re.sub(r"[a-z]", lambda m: m.group(0).upper(), low, count=1)
            out_tokens.append(low)
        else:
            out_tokens.append(tok)
        stripped = tok.rstrip("\"')]}»”’")
        at_sentence_start = bool(stripped) and stripped[-1] in ".?!"
    return " ".join(out_tokens)


def proofread_transcript_with_llm(
    segments: List[TranscriptSegment],
    provider: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    lecture_title: str = "",
    slides_text: str = "",
    keyframes: Optional[Sequence[Keyframe]] = None,
    batch_size: int = 45,
    log_fn: Optional[LogFn] = None,
) -> Tuple[List[TranscriptSegment], str]:
    raw_log = log_fn or (lambda msg: print(msg, flush=True))
    prov = (provider or "").strip().lower()
    if not prov or prov == "none":
        return segments, ""

    if not segments:
        return segments, ""

    resolved_key = resolve_llm_api_key(prov, api_key)
    secrets_to_mask = (resolved_key,) if resolved_key else ()

    def log(msg: str) -> None:
        raw_log(mask_secret(msg, secrets_to_mask))

    if not resolved_key:
        env_hint = LLM_PROVIDER_ENV_VARS.get(prov, "API_KEY")
        url_hint = LLM_KEY_URLS.get(prov, "")
        log(f"      [LLM WARN] Skipping LLM proofreading: no API key provided (set {env_hint} or paste key in GUI: {url_hint}).")
        return segments, ""

    key_err = _validate_api_key_format(resolved_key)
    if key_err:
        url_hint = LLM_KEY_URLS.get(prov, "")
        log(f"      [LLM WARN] Skipping LLM proofreading: {key_err} Get a valid key at {url_hint}")
        return segments, ""

    active_model = (model or "").strip() or DEFAULT_LLM_MODELS.get(prov, "")
    if not active_model:
        log(f"      [LLM WARN] No model specified for provider '{prov}'. Skipping LLM step.")
        return segments, ""

    fallback_candidates: Optional[List[str]] = None

    def invoke_with_auto_fallback(
        sys_p: str,
        usr_p: str,
        imgs: Optional[Sequence[Path]] = None,
        expect_json: bool = True,
    ) -> str:
        nonlocal active_model, fallback_candidates
        try:
            return _invoke_llm(
                provider=prov,
                api_key=resolved_key,
                model=active_model,
                system_prompt=sys_p,
                user_prompt=usr_p,
                image_paths=imgs,
                expect_json=expect_json,
            )
        except Exception as first_exc:
            if not _is_model_unavailable_error(first_exc):
                raise
            if fallback_candidates is None:
                fallback_candidates = _discover_fallback_models(prov, resolved_key, exclude_model=active_model)
            last_err: Exception = first_exc
            while fallback_candidates:
                cand_model = fallback_candidates.pop(0)
                _safe_exc = mask_secret(str(first_exc), secrets_to_mask)
                _reason = _safe_exc.splitlines()[0][:180] if _safe_exc else type(first_exc).__name__
                log(f"      Model '{active_model}' unavailable ({_reason}) — switching automatically to '{cand_model}'...")
                active_model = cand_model
                try:
                    return _invoke_llm(
                        provider=prov,
                        api_key=resolved_key,
                        model=active_model,
                        system_prompt=sys_p,
                        user_prompt=usr_p,
                        image_paths=imgs,
                        expect_json=expect_json,
                    )
                except Exception as cand_exc:
                    last_err = cand_exc
                    if not _is_model_unavailable_error(cand_exc):
                        raise
            raise last_err

    log(f"[3.5/4] Proofreading transcript with {prov.upper()} ({active_model})...")

    reference_blocks: List[str] = []
    if lecture_title:
        reference_blocks.append(f"Lecture Title: {lecture_title}")

    speakers = _collect_speaker_names(segments)
    if speakers:
        reference_blocks.append("Verified Zoom Participants: " + ", ".join(speakers))

    clean_slides = (slides_text or "").strip()
    if clean_slides:
        trimmed_slides = clean_slides[:14000]
        reference_blocks.append("Reference Course Slides / Notes:\n" + trimmed_slides)
        log("      Using uploaded course slides as reference.")
    elif keyframes and prov == "gemini":
        log("      Extracting terminology glossary from lecture slide screenshots (Gemini Vision)...")
        vis_glossary = _extract_visual_glossary_from_slides(
            provider=prov,
            api_key=resolved_key,
            model=active_model,
            keyframes=keyframes,
            lecture_title=lecture_title,
        )
        if vis_glossary:
            reference_blocks.append("Extracted Slide Terminology & Names:\n" + vis_glossary[:6000])
            log("      Extracted terminology glossary from slides.")

    reference_context = "\n\n".join(reference_blocks).strip()

    system_prompt = (
        "You are a precision academic transcript copy-editor for Ariel University lectures.\n"
        "Your task is to fix automatic speech recognition (ASR) phonetic misspellings, "
        "garbled proper nouns, technical terms, accidental ALL-CAPS blocks, and obvious punctuation errors.\n"
        "RULES:\n"
        "1. Do NOT summarize, paraphrase, translate, merge, split, or delete any segment.\n"
        "2. Preserve the exact wording, spoken register, and language (English, Hebrew, or Russian) of every segment.\n"
        "3. Cross-check every segment against Reference Context (slides, glossary, participant names) and fix "
        "phonetically misheard names, platforms, authors, and academic terms (for example: 'Sazua'/'Tezua'/'Suzua'/'Cezua' -> 'Cesura', "
        "'a felon'/'felon' -> 'Fallon' when referring to the author/reading, 'Maya Alina' -> 'Maya Lin') whenever clearly matching the lecture context.\n"
        "4. NEVER substitute one real geographic entity, country, or city for a different one (for example, keep 'Beirat' / 'Be'erot' if spoken in local context rather than replacing with 'Beirut').\n"
        "5. Normalize any accidental ALL-CAPS sentences into normal sentence case while keeping true short acronyms (AI, NATO, US, EU, TV, GDP) uppercase.\n"
        "6. Return ONLY valid JSON matching: {\"items\": [{\"id\": <int>, \"text\": \"<corrected text>\"}]}.\n"
        "7. Include every input id exactly once, in the same order."
    )

    updated = list(segments)
    total_changed = 0
    total_batches = (len(segments) + batch_size - 1) // batch_size

    for b_idx in range(total_batches):
        if b_idx > 0 and prov == "gemini":
            # Respect Gemini free-tier RPM ceiling without triggering 429 rate-limit errors
            time.sleep(4.2)

        start_i = b_idx * batch_size
        end_i = min(len(segments), start_i + batch_size)

        batch_items: List[Dict[str, Any]] = []
        orig_speakers: Dict[int, str] = {}
        orig_bodies: Dict[int, str] = {}

        for idx in range(start_i, end_i):
            spk, body = _split_speaker_and_body(updated[idx].text)
            orig_speakers[idx] = spk
            orig_bodies[idx] = body
            entry: Dict[str, Any] = {"id": idx, "text": body}
            if spk:
                entry["speaker"] = spk
            batch_items.append(entry)

        user_prompt = (
            f"{reference_context}\n\n"
            "Correct ASR errors in the following JSON segments and return {\"items\": [{\"id\": ..., \"text\": ...}]}:\n"
            + json.dumps({"items": batch_items}, ensure_ascii=False)
        )

        try:
            raw_resp = invoke_with_auto_fallback(
                sys_p=system_prompt,
                usr_p=user_prompt,
                expect_json=True,
            )
            parsed = _extract_json_payload(raw_resp)
            items_list = parsed.get("items") if isinstance(parsed, dict) else parsed
            if not isinstance(items_list, list):
                raise ValueError("JSON response missing 'items' list")

            batch_edits = 0
            for item in items_list:
                if not isinstance(item, dict) or "id" not in item or "text" not in item:
                    continue
                try:
                    seg_id = int(item["id"])
                except (TypeError, ValueError):
                    continue
                if seg_id not in orig_bodies:
                    continue

                new_body_raw = str(item["text"]).strip()
                _, new_body_clean = _split_speaker_and_body(new_body_raw)
                if not new_body_clean:
                    new_body_clean = new_body_raw
                new_body_clean = _normalize_all_caps_words(new_body_clean)

                old_body = orig_bodies[seg_id]
                if new_body_clean != old_body and _is_safe_correction(old_body, new_body_clean):
                    spk = orig_speakers[seg_id]
                    rebuilt = f"{spk}: {new_body_clean}" if spk else new_body_clean
                    old_seg = updated[seg_id]
                    updated[seg_id] = TranscriptSegment(
                        start=old_seg.start,
                        end=old_seg.end,
                        text=rebuilt,
                        words=old_seg.words,
                    )
                    batch_edits += 1

            total_changed += batch_edits
            log(f"      Batch {b_idx + 1}/{total_batches}: refined {batch_edits} segments.")
        except Exception as exc:
            fallback_edits = 0
            for idx in range(start_i, end_i):
                old_body = orig_bodies[idx]
                norm_body = _normalize_all_caps_words(old_body)
                if norm_body != old_body:
                    spk = orig_speakers[idx]
                    rebuilt = f"{spk}: {norm_body}" if spk else norm_body
                    old_seg = updated[idx]
                    updated[idx] = TranscriptSegment(
                        start=old_seg.start,
                        end=old_seg.end,
                        text=rebuilt,
                        words=old_seg.words,
                    )
                    fallback_edits += 1
            total_changed += fallback_edits
            safe_exc = mask_secret(str(exc), secrets_to_mask)
            log(f"      [LLM WARN] Batch {b_idx + 1}/{total_batches} kept original text ({safe_exc}).")

    # Final caps-normalization sweep — applies to every segment regardless of whether
    # the LLM batch returned edits, skipped a segment, or failed (timeout/error).
    # Idempotent: segments already normalized above will not be touched again.
    for _seg_id in range(len(updated)):
        _old_seg = updated[_seg_id]
        _spk, _body = _split_speaker_and_body(_old_seg.text)
        if not _body:
            continue
        _norm = _normalize_all_caps_words(_body)
        if _norm == _body:
            continue
        _rebuilt = f"{_spk}: {_norm}" if _spk else _norm
        updated[_seg_id] = TranscriptSegment(
            start=_old_seg.start,
            end=_old_seg.end,
            text=_rebuilt,
            words=_old_seg.words,
        )
        total_changed += 1

    summary = f"LLM Proofread ({active_model}, {total_changed} edits)"
    log(f"      LLM proofreading complete: {total_changed} segments refined.")
    return updated, summary
