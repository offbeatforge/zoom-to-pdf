"""Zoom cloud recording stream/VTT capture via headless managed Chrome profile (no visible browser window)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

from playwright.sync_api import BrowserContext, Playwright, Request, sync_playwright

from .config import get_browser_profile_dir
from .media_utils import (
    extract_clean_title,
    is_generic_zoom_title,
    parse_iso_media_timestamp,
    parse_zoom_page_date_text,
)

EmitFn = Callable[[str, str], None]

AUTH_HOST_KEYWORDS = (
    "microsoftonline",
    "adfs",
    "accounts.google",
    "okta.com",
    "onelogin.com",
    "sso.",
)

AUTH_PATH_PREFIXES = (
    "/signin",
    "/login",
    "/saml",
    "/oauth",
    "/sso",
    "/rec/passcode",
)

ZOOM_API_TITLE_KEYS = (
    "topic",
    "meetingTopic",
    "meeting_topic",
    "recordingTopic",
    "recording_topic",
    "meetingName",
    "recordingName",
    "title",
)


def _fmt_vtt_ts(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _parse_any_ts_to_seconds(val: Any) -> Optional[float]:
    """Convert Zoom numeric (sec or ms) or string ('00:01:23.450' / '01:23') timestamp to seconds."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        num = float(val)
        if num < 0:
            return None
        # Heuristic: Zoom timeline offsets are often in milliseconds (> 36000)
        return num / 1000.0 if num > 36_000 else num
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        if re.fullmatch(r"\d+(\.\d+)?", s):
            num = float(s)
            return num / 1000.0 if num > 36_000 else num
        m = re.match(r"^(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:[.,](\d{1,3}))?$", s)
        if m:
            h = int(m.group(1) or 0)
            mi = int(m.group(2))
            sec = int(m.group(3))
            ms_raw = (m.group(4) or "0").ljust(3, "0")[:3]
            return h * 3600 + mi * 60 + sec + int(ms_raw) / 1000.0
    return None


def _extract_topic_from_zoom_json(data: Any) -> str:
    """Extract a real non-generic meeting/recording topic from a Zoom API JSON payload."""
    found = ""

    def walk(obj: Any, depth: int = 0) -> None:
        nonlocal found
        if found or depth > 6:
            return
        if isinstance(obj, dict):
            for key in ZOOM_API_TITLE_KEYS:
                val = obj.get(key)
                if isinstance(val, str):
                    cand = " ".join(val.split()).strip()
                    if 2 <= len(cand) <= 180 and not is_generic_zoom_title(cand):
                        found = cand
                        return
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    walk(v, depth + 1)
                    if found:
                        return
        elif isinstance(obj, list):
            for item in obj[:10]:
                if isinstance(item, (dict, list)):
                    walk(item, depth + 1)
                    if found:
                        return

    walk(data)
    return found


def _extract_vtt_from_zoom_json(data: Any) -> Optional[str]:
    """
    Convert Zoom's JSON transcript payload (e.g. timeline/cues/transcript list) into a standard WebVTT string.
    Supports multiple Zoom web player API schemas.
    """
    cues: List[Tuple[float, Optional[float], str, str]] = []

    def walk(obj: Any, depth: int = 0) -> None:
        if depth > 7:
            return
        if isinstance(obj, dict):
            for key in ("timeline", "transcript", "transcriptList", "cues", "sentences", "items", "list"):
                val = obj.get(key)
                if isinstance(val, list) and len(val) >= 2:
                    extracted = _parse_cue_list(val)
                    if extracted:
                        cues.extend(extracted)
                        return
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    walk(v, depth + 1)
        elif isinstance(obj, list):
            if len(obj) >= 2 and isinstance(obj[0], dict):
                extracted = _parse_cue_list(obj)
                if extracted:
                    cues.extend(extracted)
                    return
            for item in obj[:20]:
                if isinstance(item, (dict, list)):
                    walk(item, depth + 1)

    def _parse_cue_list(items: List[Any]) -> List[Tuple[float, Optional[float], str, str]]:
        out: List[Tuple[float, Optional[float], str, str]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            text = (
                item.get("text")
                or item.get("content")
                or item.get("utterance")
                or item.get("sentence")
                or ""
            )
            if not isinstance(text, str) or not text.strip():
                continue
            start_raw = None
            for k in ("ts", "start_time", "startTime", "start", "from", "offset", "begin", "time"):
                if k in item and item[k] is not None:
                    start_raw = item[k]
                    break
            start_s = _parse_any_ts_to_seconds(start_raw)
            if start_s is None:
                continue

            end_raw = None
            for k in ("end_ts", "end_time", "endTime", "end", "to"):
                if k in item and item[k] is not None:
                    end_raw = item[k]
                    break
            end_s = _parse_any_ts_to_seconds(end_raw)

            speaker = ""
            users = item.get("users")
            if isinstance(users, list) and users:
                u0 = users[0]
                if isinstance(u0, dict):
                    speaker = str(u0.get("username") or u0.get("name") or u0.get("userName") or "").strip()
                elif isinstance(u0, str):
                    speaker = u0.strip()
            if not speaker:
                for sk in ("speaker", "username", "userName", "user_name", "name"):
                    sv = item.get(sk)
                    if isinstance(sv, str) and sv.strip():
                        speaker = sv.strip()
                        break

            out.append((start_s, end_s, speaker, " ".join(text.split())))
        return out if len(out) >= 2 else []

    walk(data)
    if len(cues) < 2:
        return None

    cues.sort(key=lambda c: c[0])
    blocks: List[str] = ["WEBVTT", ""]
    for idx, (st, en, spk, txt) in enumerate(cues, 1):
        if en is None or en <= st:
            if idx < len(cues) and cues[idx][0] > st:
                en = cues[idx][0]
            else:
                en = st + 4.0
        line = f"{spk}: {txt}" if spk else txt
        blocks.append(f"{idx}\n{_fmt_vtt_ts(st)} --> {_fmt_vtt_ts(en)}\n{line}")
    return "\n\n".join(blocks)


def _extract_transcript_urls_from_json(body_txt: str, base_url: str) -> List[str]:
    """Find any VTT / transcript URLs embedded in Zoom play/info JSON responses."""
    urls: List[str] = []
    for m in re.finditer(r'"((?:https?:\\?/\\?/|\\?/)[^"\s]{6,600})"', body_txt):
        raw = m.group(1).replace("\\/", "/").replace("\\u0026", "&")
        low = raw.lower()
        if any(ext in low for ext in (".mp4", ".jpg", ".jpeg", ".png", ".js", ".css", ".woff", ".svg")):
            continue
        if (
            ".vtt" in low
            or "type=transcript" in low
            or "/transcript" in low
            or "play/transcript" in low
            or "cc_url" in low
            or "subtitle" in low
        ):
            full = urljoin(base_url, raw) if raw.startswith("/") else raw
            if full.startswith("http") and full not in urls:
                urls.append(full)
    return urls


def _launch_managed_context(
    p: Playwright,
    emit: EmitFn,
    headless: bool = True,
    profile_dir: Optional[Path] = None,
) -> BrowserContext:
    """
    Launch a persistent Playwright browser context using system Google Chrome (channel='chrome')
    with automatic fallback to Playwright's bundled Chromium.
    Runs invisibly in headless mode by default (no browser window appears on screen).
    """
    user_data_dir = profile_dir or get_browser_profile_dir()
    user_data_dir.mkdir(parents=True, exist_ok=True)

    launch_args = [
        "--disable-blink-features=AutomationControlled",
        "--no-first-run",
        "--no-default-browser-check",
        "--mute-audio",
    ]
    ignore_args = ["--enable-automation"]
    mode_tag = "headless background" if headless else "visible"

    chrome_err: Optional[Exception] = None
    try:
        ctx = p.chromium.launch_persistent_context(
            user_data_dir=str(user_data_dir),
            channel="chrome",
            headless=headless,
            viewport={"width": 1440, "height": 900} if headless else None,
            args=launch_args,
            ignore_default_args=ignore_args,
        )
        emit("log", f"      Browser: System Google Chrome ({mode_tag}).")
        return ctx
    except Exception as exc:
        chrome_err = exc
        err_l = str(exc).lower()
        if "profile" in err_l or "singleton" in err_l or "already in use" in err_l or "processsingleton" in err_l:
            raise RuntimeError(
                "The managed Zoom Chrome profile is currently locked by another process.\n"
                "Close any open Zoom Chrome window and try again."
            ) from exc
        emit("log", f"      System Google Chrome unavailable ({exc.__class__.__name__}), falling back to bundled Chromium...")

    try:
        ctx = p.chromium.launch_persistent_context(
            user_data_dir=str(user_data_dir),
            headless=headless,
            viewport={"width": 1440, "height": 900} if headless else None,
            args=launch_args,
            ignore_default_args=ignore_args,
        )
        emit("log", f"      Browser: Bundled Chromium ({mode_tag}).")
        return ctx
    except Exception as fallback_exc:
        raise RuntimeError(
            "Could not launch System Google Chrome or bundled Playwright Chromium.\n"
            "Make sure Google Chrome is installed or run 'playwright install chromium'.\n\n"
            f"Chrome error: {chrome_err}\nChromium error: {fallback_exc}"
        ) from fallback_exc


def _has_video_player(page) -> bool:
    try:
        if page.locator("video").count() > 0:
            return True
    except Exception:
        pass
    return False


def _looks_like_login_or_passcode_page(page) -> bool:
    """
    Strictly detect real login / SSO / passcode gates without false positives on public Zoom recordings.
    """
    if _has_video_player(page):
        return False

    try:
        raw_url = page.url or ""
        parsed = urlparse(raw_url)
        host_l = (parsed.netloc or "").lower()
        path_l = (parsed.path or "").lower()

        if any(k in host_l for k in AUTH_HOST_KEYWORDS):
            return True

        if any(path_l.startswith(pref) for pref in AUTH_PATH_PREFIXES):
            return True

        pwd_loc = page.locator("input[type='password']")
        if pwd_loc.count() > 0 and pwd_loc.first.is_visible(timeout=200):
            return True
    except Exception:
        pass

    return False


def _dismiss_cookie_banners(page) -> bool:
    """Dismiss OneTrust / Zoom cookie consent overlays that can block Transcript tab clicks."""
    selectors = (
        "#onetrust-accept-btn-handler",
        "#onetrust-reject-all-handler",
        "button:has-text('Accept Cookies')",
        "button:has-text('Accept All')",
        "button:has-text('Agree and Proceed')",
        "button:has-text('I Agree')",
        "button:has-text('Принять')",
        "button[aria-label='Close' i]",
    )
    for sel in selectors:
        try:
            loc = page.locator(sel).first
            if loc.is_visible(timeout=250):
                loc.click(timeout=1000)
                return True
        except Exception:
            continue
    return False


def _try_click_transcript_tab(page) -> bool:
    """Click the Audio Transcript tab/button in English, Russian, or Hebrew Zoom UIs."""
    selectors = (
        "button:has-text('Audio Transcript')",
        "[role='tab']:has-text('Audio Transcript')",
        "text='Audio Transcript'",
        "button:has-text('Transcript')",
        "[role='tab']:has-text('Transcript')",
        "button[aria-label*='Transcript' i]",
        "[data-testid*='transcript' i]",
        "[class*='transcript-tab' i]",
        "button:has-text('Расшифровка')",
        "text='Расшифровка аудиосвязи'",
        "button:has-text('תמלול')",
    )
    for sel in selectors:
        try:
            loc = page.locator(sel).first
            if loc.is_visible(timeout=250):
                loc.click(timeout=1200)
                return True
        except Exception:
            continue
    return False


def _extract_dom_title(page) -> str:
    """Inspect Zoom player DOM headings and return the first non-generic recording title."""
    selectors = (
        "h1",
        ".recording-title",
        "[class*='recording-title' i]",
        "[class*='recording-name' i]",
        "[class*='meeting-topic' i]",
        "[class*='topic' i]",
        "[data-testid*='title' i]",
        "[class*='header'] [class*='title' i]",
        "[class*='title' i]",
    )
    for sel in selectors:
        try:
            loc = page.locator(sel)
            cnt = min(loc.count(), 6)
            for idx in range(cnt):
                txt = (loc.nth(idx).inner_text(timeout=350) or "").strip()
                first_line = txt.splitlines()[0].strip() if txt else ""
                if 2 <= len(first_line) <= 160 and not is_generic_zoom_title(first_line):
                    return first_line
        except Exception:
            continue
    return ""


def _scrape_transcript_from_dom(page) -> str:
    """
    Extract Audio Transcript cues from Zoom's rendered DOM (supports main document and iframes,
    both multi-line 'Speaker / 00:05 / Text' and inline 'Speaker 00:05 / Text' layouts).
    """
    js_scraper = """() => {
        const tsExact = /^(\\d{1,2}:)?\\d{1,2}:\\d{2}$/;
        const tsInline = /\\b(?:(\\d{1,2}):)?(\\d{1,2}):(\\d{2})\\b/;

        const toSec = (str) => {
            const m = str.match(tsInline);
            if (!m) return null;
            const h = m[1] ? Number(m[1]) : 0;
            const mi = Number(m[2]);
            const sc = Number(m[3]);
            return h * 3600 + mi * 60 + sc;
        };

        const fmt = (s) => {
            const h = String(Math.floor(s / 3600)).padStart(2, '0');
            const m = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
            const sc = String(s % 60).padStart(2, '0');
            return `${h}:${m}:${sc}.000`;
        };

        const containers = Array.from(document.querySelectorAll(
            'li.transcript-list-item, [class*="transcript-list"] li, [class*="transcript"] li, ' +
            '[class*="timeline"] li, [class*="transcript-item"], [class*="transcript"] [role="listitem"], ' +
            '[class*="transcript"] div, [class*="cue"]'
        ));

        const cues = [];
        const seen = new Set();

        for (const el of containers) {
            if (el.querySelectorAll('li').length > 1) continue;
            const raw = (el.innerText || '').trim();
            if (!raw || raw.length < 6 || raw.length > 1800) continue;

            const lines = raw.split(/\\r?\\n/).map(s => s.trim()).filter(Boolean);
            if (lines.length < 2) continue;

            let tsIdx = lines.findIndex(l => tsExact.test(l));
            let sec = null;
            let speaker = '';
            let body = '';

            if (tsIdx !== -1) {
                sec = toSec(lines[tsIdx]);
                if (tsIdx > 0) speaker = lines[0];
                body = lines.slice(tsIdx + 1).join(' ').trim();
            } else {
                tsIdx = lines.findIndex(l => tsInline.test(l) && l.length <= 80);
                if (tsIdx === -1) continue;
                sec = toSec(lines[tsIdx]);
                const cleanedHeader = lines[tsIdx].replace(tsInline, '').replace(/[|\\-–—]+$/g, '').trim();
                if (cleanedHeader && cleanedHeader.length <= 48) {
                    speaker = cleanedHeader;
                } else if (tsIdx > 0 && lines[0].length <= 48) {
                    speaker = lines[0];
                }
                body = lines.slice(tsIdx + 1).join(' ').trim();
            }

            if (sec === null || !body || body.length < 2) continue;
            if (tsExact.test(body)) continue;

            const key = `${sec}|${body}`;
            if (seen.has(key)) continue;
            seen.add(key);

            cues.push({
                sec,
                start: fmt(sec),
                end: fmt(sec + 4),
                text: speaker ? `${speaker}: ${body}` : body,
            });
        }

        if (cues.length < 2) return '';
        cues.sort((a, b) => a.sec - b.sec);
        for (let i = 0; i < cues.length - 1; i++) {
            if (cues[i + 1].sec > cues[i].sec) {
                cues[i].end = cues[i + 1].start;
            }
        }
        return 'WEBVTT\\n\\n' + cues.map((c, idx) => `${idx + 1}\\n${c.start} --> ${c.end}\\n${c.text}`).join('\\n\\n');
    }"""

    best = ""
    frames = [page.main_frame] + [f for f in page.frames if f != page.main_frame]
    for frame in frames:
        try:
            res = frame.evaluate(js_scraper)
            if isinstance(res, str) and len(res) > len(best):
                best = res
        except Exception:
            continue
    return best


def _capture_attempt(
    p: Playwright,
    zoom_url: str,
    emit: EmitFn,
    capture_vtt: bool,
    headless: bool,
    timeout_sec: int,
    login_wait_sec: int,
) -> Tuple[Optional[str], Dict[str, str], str, Optional[str], Optional[datetime], bool]:
    """
    Run one capture pass. Returns (mp4_url, headers, clean_title, vtt_body, zoom_page_dt, needs_visible_auth).
    """
    captured_url: Optional[str] = None
    captured_headers: Dict[str, str] = {}
    seen_vtt_urls: List[str] = []
    captured_vtt_body: Optional[str] = None
    captured_vtt_source: str = ""
    zoom_page_dt: Optional[datetime] = None
    api_title: str = ""

    def is_mp4_media_request(req: Request) -> bool:
        url_l = req.url.lower()
        if ".mp4" not in url_l:
            return False
        if any(ext in url_l for ext in (".jpg", ".png", ".vtt", ".js", ".css")):
            return False
        return True

    def is_vtt_transcript_request(url: str) -> bool:
        url_l = url.lower()
        if any(ext in url_l for ext in (".mp4", ".jpg", ".jpeg", ".png", ".js", ".css", ".woff", ".svg")):
            return False
        return (
            ".vtt" in url_l
            or "transcript" in url_l
            or "timeline" in url_l
            or "type=cc" in url_l
            or "subtitle" in url_l
        )

    def is_valid_vtt(txt: object) -> bool:
        return isinstance(txt, str) and "-->" in txt and len(txt.strip()) > 40

    def try_ingest_transcript_payload(raw_txt: str, source_label: str, base_url: str) -> None:
        nonlocal captured_vtt_body, captured_vtt_source, api_title
        if not raw_txt:
            return
        if is_valid_vtt(raw_txt):
            if captured_vtt_body is None or len(raw_txt) > len(captured_vtt_body):
                captured_vtt_body = raw_txt
                captured_vtt_source = source_label
            return
        stripped = raw_txt.lstrip()
        if stripped.startswith("{") or stripped.startswith("["):
            for u in _extract_transcript_urls_from_json(raw_txt, base_url):
                if u not in seen_vtt_urls:
                    seen_vtt_urls.append(u)
            try:
                parsed_json = json.loads(raw_txt)
                if not api_title:
                    t_cand = _extract_topic_from_zoom_json(parsed_json)
                    if t_cand:
                        api_title = t_cand
                converted_vtt = _extract_vtt_from_zoom_json(parsed_json)
                if is_valid_vtt(converted_vtt):
                    assert converted_vtt is not None
                    if captured_vtt_body is None or len(converted_vtt) > len(captured_vtt_body):
                        captured_vtt_body = converted_vtt
                        captured_vtt_source = f"{source_label} (JSON->VTT)"
            except Exception:
                pass

    context = _launch_managed_context(p, emit=emit, headless=headless)
    page = context.pages[0] if context.pages else context.new_page()

    def on_request(req: Request) -> None:
        nonlocal captured_url, captured_headers
        if captured_url is None and is_mp4_media_request(req):
            captured_url = req.url
            captured_headers = dict(req.all_headers())
        if capture_vtt and is_vtt_transcript_request(req.url):
            if req.url not in seen_vtt_urls:
                seen_vtt_urls.append(req.url)

    def on_response(resp) -> None:
        nonlocal zoom_page_dt, api_title
        resp_url = resp.url
        resp_url_l = resp_url.lower()
        if resp.status != 200:
            return

        ct = (resp.headers or {}).get("content-type", "").lower()

        if capture_vtt and is_vtt_transcript_request(resp_url):
            if resp_url not in seen_vtt_urls:
                seen_vtt_urls.append(resp_url)
            try:
                txt = resp.body().decode("utf-8", errors="replace")
                try_ingest_transcript_payload(txt, "network response", resp_url)
            except Exception:
                pass

        # Inspect Zoom recording info JSON endpoints for title, recording date, and embedded VTT/transcript data
        if "json" in ct and (
            "/rec/" in resp_url_l
            or "recording" in resp_url_l
            or "play/info" in resp_url_l
            or "transcript" in resp_url_l
            or "/nws/" in resp_url_l
        ):
            try:
                body_txt = resp.body().decode("utf-8", errors="replace")
                if not api_title:
                    try:
                        parsed_meta = json.loads(body_txt)
                        t_cand = _extract_topic_from_zoom_json(parsed_meta)
                        if t_cand:
                            api_title = t_cand
                    except Exception:
                        pass
                if zoom_page_dt is None:
                    m_json_dt = re.search(
                        r'"(?:recordingStartTime|startTime|meetingStartTime|createTime)"\s*:\s*"([^"]+)"',
                        body_txt,
                    )
                    if m_json_dt:
                        zoom_page_dt = (
                            parse_iso_media_timestamp(m_json_dt.group(1))
                            or parse_zoom_page_date_text(m_json_dt.group(1))
                        )
                if capture_vtt:
                    try_ingest_transcript_payload(body_txt, "Zoom API JSON", resp_url)
            except Exception:
                pass

    page.on("request", on_request)
    page.on("response", on_response)

    try:
        page.goto(zoom_url, wait_until="domcontentloaded", timeout=60_000)

        deadline_ms = timeout_sec * 1000
        elapsed_ms = 0
        play_clicked = False
        cookies_dismissed = False
        last_tab_click_ms = -10_000
        login_prompted = False
        re_navigated_after_login = False

        while elapsed_ms < deadline_ms:
            have_mp4 = captured_url is not None
            have_vtt = (not capture_vtt) or is_valid_vtt(captured_vtt_body)
            if have_mp4 and have_vtt:
                break
            if have_mp4 and not capture_vtt and elapsed_ms >= 6000:
                break
            # Give transcript tab / APIs up to 22s to load after opening page
            if have_mp4 and capture_vtt and elapsed_ms >= 22_000:
                break

            if not have_mp4 and elapsed_ms >= 2000 and _looks_like_login_or_passcode_page(page):
                if headless:
                    return None, {}, "", None, None, True
                if not login_prompted:
                    login_prompted = True
                    deadline_ms = max(deadline_ms, elapsed_ms + login_wait_sec * 1000)
                    try:
                        page.bring_to_front()
                    except Exception:
                        pass
                    emit("status", "Waiting for Zoom / passcode in Chrome window...")
                    emit("log", "      [AUTH] Complete sign-in or enter passcode in the opened Chrome window...")
                page.wait_for_timeout(1000)
                elapsed_ms += 1000
                continue

            if login_prompted and not _looks_like_login_or_passcode_page(page):
                emit("status", "Login completed — opening Zoom recording...")
                login_prompted = False
                play_clicked = False
                last_tab_click_ms = -10_000
                cur_path = (urlparse(page.url or "").path or "").lower()
                if not re_navigated_after_login and "/rec/" not in cur_path:
                    re_navigated_after_login = True
                    try:
                        page.goto(zoom_url, wait_until="domcontentloaded", timeout=60_000)
                    except Exception:
                        pass

            page.wait_for_timeout(1000)
            elapsed_ms += 1000

            if not cookies_dismissed and elapsed_ms >= 1500:
                if _dismiss_cookie_banners(page):
                    cookies_dismissed = True
                    emit("log", "      Dismissed Zoom cookie consent banner.")

            if elapsed_ms >= 2500 and not play_clicked:
                play_clicked = True
                for selector in (
                    "button[aria-label*='Play' i]",
                    "button[aria-label*='Воспроизвести' i]",
                    ".vjs-big-play-button",
                    "video",
                ):
                    try:
                        loc = page.locator(selector).first
                        if loc.is_visible(timeout=350):
                            loc.click(timeout=1200)
                            break
                    except Exception:
                        continue

            if capture_vtt and not is_valid_vtt(captured_vtt_body) and (elapsed_ms - last_tab_click_ms) >= 3500:
                if _try_click_transcript_tab(page):
                    last_tab_click_ms = elapsed_ms
                elif elapsed_ms >= 3500:
                    last_tab_click_ms = elapsed_ms - 1500

        if not captured_url:
            return None, {}, "", None, None, False

        # Fallback 1: Fetch any seen transcript/VTT URLs directly inside page session
        if capture_vtt and not is_valid_vtt(captured_vtt_body) and seen_vtt_urls:
            prioritized_urls = sorted(
                seen_vtt_urls,
                key=lambda u: (
                    0 if ".vtt" in u.lower() else (1 if "type=transcript" in u.lower() else 2)
                ),
            )
            for v_url in prioritized_urls:
                try:
                    txt = page.evaluate(
                        """async (u) => {
                            const r = await fetch(u, { credentials: 'include', cache: 'no-store' });
                            if (!r.ok) return '';
                            return await r.text();
                        }""",
                        v_url,
                    )
                    if isinstance(txt, str) and txt.strip():
                        try_ingest_transcript_payload(txt, "page fetch", v_url)
                        if is_valid_vtt(captured_vtt_body):
                            break
                except Exception:
                    continue

        # Fallback 2: Check browser Performance Resource Timing API for missed VTT/transcript URLs
        if capture_vtt and not is_valid_vtt(captured_vtt_body):
            try:
                perf_urls = page.evaluate(
                    """() => performance.getEntriesByType('resource')
                        .map(e => e.name)
                        .filter(n => {
                            const l = String(n).toLowerCase();
                            return l.includes('vtt') || l.includes('transcript') || l.includes('timeline');
                        })"""
                )
                if isinstance(perf_urls, list):
                    for v_url in sorted(
                        perf_urls,
                        key=lambda u: (0 if ".vtt" in str(u).lower() or "type=transcript" in str(u).lower() else 1),
                    ):
                        try:
                            txt = page.evaluate(
                                """async (u) => {
                                    const r = await fetch(u, { credentials: 'include', cache: 'no-store' });
                                    if (!r.ok) return '';
                                    return await r.text();
                                }""",
                                str(v_url),
                            )
                            if isinstance(txt, str) and txt.strip():
                                try_ingest_transcript_payload(txt, "performance fetch", str(v_url))
                                if is_valid_vtt(captured_vtt_body):
                                    break
                        except Exception:
                            continue
            except Exception:
                pass

        # Fallback 3: Scrape rendered Audio Transcript panel from DOM / iframes
        if capture_vtt and not is_valid_vtt(captured_vtt_body):
            dom_vtt = _scrape_transcript_from_dom(page)
            if is_valid_vtt(dom_vtt):
                captured_vtt_body = dom_vtt
                captured_vtt_source = "DOM transcript panel"

        if capture_vtt:
            if is_valid_vtt(captured_vtt_body):
                emit("log", f"      Audio Transcript source: {captured_vtt_source}.")
            else:
                emit(
                    "log",
                    f"      [VTT diagnostic] No valid transcript captured (seen {len(seen_vtt_urls)} candidate URLs).",
                )

        # Resolve authentic lecture title (wait briefly if Zoom SPA still shows 'Recordings Player Page')
        raw_title = ""
        h1_text = ""
        clean_title = ""
        for _ in range(7):
            try:
                raw_title = page.title()
            except Exception:
                raw_title = ""
            h1_text = _extract_dom_title(page)
            clean_title = extract_clean_title(raw_title, h1_text, api_title=api_title)
            if clean_title:
                break
            page.wait_for_timeout(500)

        if zoom_page_dt is None:
            try:
                page_snippet = page.evaluate(
                    """() => {
                        const sels = ['[class*="time"]', '[class*="date"]', '.info', 'header', 'h1'];
                        let out = '';
                        for (const s of sels) {
                            document.querySelectorAll(s).forEach(el => {
                                const t = (el.innerText || '').trim();
                                if (t && t.length < 160) out += ' | ' + t;
                            });
                        }
                        return out.slice(0, 2000);
                    }"""
                )
                if isinstance(page_snippet, str):
                    zoom_page_dt = parse_zoom_page_date_text(page_snippet)
            except Exception:
                pass

        cookies = context.cookies([captured_url, zoom_url, "https://zoom.us"])
        if cookies:
            captured_headers["cookie"] = "; ".join(
                f"{c['name']}={c['value']}" for c in cookies
            )

        if not clean_title:
            clean_title = f"Zoom_Lecture_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        return captured_url, captured_headers, clean_title, captured_vtt_body, zoom_page_dt, False
    finally:
        try:
            context.close()
        except Exception:
            pass


def capture_zoom_assets(
    zoom_url: str,
    emit: EmitFn,
    capture_vtt: bool = False,
    timeout_sec: int = 45,
    login_wait_sec: int = 180,
) -> Tuple[str, Dict[str, str], str, Optional[str], Optional[datetime]]:
    """
    Intercept Zoom MP4 stream, recording metadata, and (optionally) WebVTT transcript
    in invisible headless Chrome mode. Only opens a visible window if the link actually
    requires a passcode or SSO sign-in.
    """
    with sync_playwright() as p:
        emit("log", "[1/4] Opening Zoom link in invisible background browser...")
        mp4_url, headers, title, vtt_body, zoom_page_dt, needs_auth = _capture_attempt(
            p=p,
            zoom_url=zoom_url,
            emit=emit,
            capture_vtt=capture_vtt,
            headless=True,
            timeout_sec=timeout_sec,
            login_wait_sec=login_wait_sec,
        )

        if needs_auth:
            emit("log", "      Recording requires sign-in or passcode — opening visible Chrome window...")
            mp4_url, headers, title, vtt_body, zoom_page_dt, _ = _capture_attempt(
                p=p,
                zoom_url=zoom_url,
                emit=emit,
                capture_vtt=capture_vtt,
                headless=False,
                timeout_sec=timeout_sec,
                login_wait_sec=login_wait_sec,
            )

        if not mp4_url:
            raise TimeoutError(
                "Timed out waiting for the Zoom .mp4 stream.\n"
                "Verify that the Zoom recording link is valid and accessible."
            )

        return mp4_url, headers, title, vtt_body, zoom_page_dt


def download_mp4_with_curl(
    mp4_url: str,
    headers: Dict[str, str],
    out_mp4: Path,
    emit: EmitFn,
) -> None:
    emit("status", "Downloading MP4 recording...")
    emit("log", f"[2/4] Downloading source video to: {out_mp4.name}")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    skip_keys = {"range", "host", "content-length", "accept-encoding"}
    cmd = ["curl.exe", "-fL", "-R", "-sS", mp4_url]

    has_referer = False
    for k, v in headers.items():
        kl = k.lower()
        if kl.startswith(":") or kl in skip_keys:
            continue
        if kl == "referer":
            has_referer = True
        cmd.extend(["-H", f"{k}: {v}"])

    if not has_referer:
        cmd.extend(["-H", "Referer: https://ariel-ac-il.zoom.us/"])

    cmd.extend(["-o", str(out_mp4)])

    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=creationflags,
    )

    while proc.poll() is None:
        if out_mp4.exists():
            mb = out_mp4.stat().st_size / (1024 * 1024)
            emit("status", f"Downloading MP4... {mb:.1f} MB received")
        threading.Event().wait(0.6)

    _, stderr_txt = proc.communicate()
    if proc.returncode != 0 or not out_mp4.exists():
        raise RuntimeError(
            f"curl.exe failed (exit code {proc.returncode}).\n{stderr_txt.strip()}"
        )

    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    if size_mb < 1.0:
        raise RuntimeError(
            f"Downloaded file is too small ({out_mp4.stat().st_size} bytes) — "
            "Zoom returned an error response instead of the video."
        )
    emit("log", f"      Source video downloaded ({size_mb:.1f} MB).")


def finalize_output_video(
    raw_mp4: Path,
    final_mp4: Path,
    video_q_cfg: Dict[str, str],
    audio_q_cfg: Dict[str, str],
    use_nvenc: bool,
    emit: EmitFn,
) -> None:
    v_mode = video_q_cfg["mode"]
    a_mode = audio_q_cfg["mode"]

    if v_mode == "copy" and a_mode == "copy":
        emit("log", "[4/4] Keeping original video & audio streams (no re-encode needed).")
        if raw_mp4.resolve() != final_mp4.resolve():
            final_mp4.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(raw_mp4), str(final_mp4))
        return

    emit("status", "Encoding final MP4 to selected quality...")
    emit("log", f"[4/4] Encoding final MP4 (video={v_mode}, audio={a_mode})...")
    final_mp4.parent.mkdir(parents=True, exist_ok=True)
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

    def build_ffmpeg_cmd(prefer_nvenc: bool) -> List[str]:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_mp4)]
        if v_mode == "copy":
            cmd.extend(["-c:v", "copy"])
        else:
            h = video_q_cfg["height"]
            cmd.extend(["-vf", f"scale=-2:'min({h},ih)'"])
            if prefer_nvenc:
                cmd.extend([
                    "-c:v",
                    "h264_nvenc",
                    "-preset",
                    "p4",
                    "-rc",
                    "vbr",
                    "-cq",
                    video_q_cfg["cq"],
                    "-b:v",
                    "0",
                ])
            else:
                cmd.extend([
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    video_q_cfg["crf"],
                ])

        if a_mode == "copy":
            cmd.extend(["-c:a", "copy"])
        else:
            cmd.extend([
                "-c:a",
                "aac",
                "-b:a",
                audio_q_cfg["bitrate"],
                "-ac",
                audio_q_cfg["channels"],
            ])

        cmd.extend(["-map_metadata", "0", "-movflags", "+faststart", str(final_mp4)])
        return cmd

    ok = False
    if v_mode == "transcode" and use_nvenc:
        res = subprocess.run(
            build_ffmpeg_cmd(prefer_nvenc=True),
            capture_output=True,
            text=True,
            creationflags=creationflags,
        )
        ok = res.returncode == 0 and final_mp4.exists()
        if not ok:
            emit("log", "      NVENC unavailable/busy, switching to CPU libx264...")

    if not ok:
        res = subprocess.run(
            build_ffmpeg_cmd(prefer_nvenc=False),
            capture_output=True,
            text=True,
            creationflags=creationflags,
        )
        if res.returncode != 0 or not final_mp4.exists():
            raise RuntimeError(f"FFmpeg re-encode failed:\n{res.stderr.strip()}")

    final_mb = final_mp4.stat().st_size / (1024 * 1024)
    emit("log", f"      Final video saved ({final_mb:.1f} MB): {final_mp4.name}")
