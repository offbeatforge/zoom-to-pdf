"""Background GitHub Releases update checker, SHA-256 verifier, and Inno Setup launcher."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import urlparse

from . import version as app_version


DEFAULT_CHECK_INTERVAL_HOURS = 24.0
_LAST_CHECK_KEY = "last_update_check_ts"
_SKIPPED_VERSION_KEY = "skipped_update_version"
_VERSION_RE = re.compile(r"^\s*v?(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:[-._]?(.*))?$")
_SHA256_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")


@dataclass(frozen=True)
class ReleaseInfo:
    version: str
    tag_name: str
    html_url: str
    release_notes: str = ""
    published_at: str = ""
    installer_name: str = ""
    installer_url: str = ""
    installer_size: int = 0
    sha256_url: str = ""


@dataclass(frozen=True)
class UpdateCheckResult:
    status: str  # "update_available" | "up_to_date" | "no_releases" | "error"
    current_version: str
    release: Optional[ReleaseInfo] = None
    error: str = ""


def parse_version(raw: str) -> Tuple[int, int, int, int, str]:
    """
    Parse SemVer string into a comparable tuple.
    Stable releases sort higher than pre-releases of the same numeric version:
    1.0.0 > 1.0.0-rc1 > 1.0.0-beta1.
    """
    m = _VERSION_RE.match((raw or "").strip())
    if not m:
        return (0, 0, 0, 0, "")
    major = int(m.group(1) or 0)
    minor = int(m.group(2) or 0)
    patch = int(m.group(3) or 0)
    suffix = (m.group(4) or "").strip().lower()
    is_stable = 1 if not suffix else 0
    return (major, minor, patch, is_stable, suffix)


def is_newer_version(candidate: str, current: str) -> bool:
    return parse_version(candidate) > parse_version(current)


def _github_repo_slug(github_url: Optional[str] = None) -> str:
    raw = (github_url or str(getattr(app_version, "GITHUB_URL", "") or "")).strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1].removesuffix('.git')}"
    return ""


def get_latest_release_api_url(github_url: Optional[str] = None) -> str:
    slug = _github_repo_slug(github_url)
    if not slug:
        return ""
    return f"https://api.github.com/repos/{slug}/releases/latest"


def get_releases_page_url(github_url: Optional[str] = None) -> str:
    slug = _github_repo_slug(github_url)
    if not slug:
        return str(getattr(app_version, "GITHUB_URL", "") or "").strip()
    return f"https://github.com/{slug}/releases"


def should_auto_check(
    settings: Dict[str, Any],
    interval_hours: float = DEFAULT_CHECK_INTERVAL_HOURS,
    now_ts: Optional[float] = None,
) -> bool:
    now = time.time() if now_ts is None else float(now_ts)
    try:
        last_ts = float(settings.get(_LAST_CHECK_KEY, 0.0) or 0.0)
    except (TypeError, ValueError):
        last_ts = 0.0
    if last_ts <= 0.0:
        return True
    return (now - last_ts) >= max(1.0, interval_hours) * 3600.0


def record_check_timestamp(settings: Dict[str, Any], now_ts: Optional[float] = None) -> None:
    settings[_LAST_CHECK_KEY] = int(time.time() if now_ts is None else now_ts)


def get_skipped_version(settings: Dict[str, Any]) -> str:
    return str(settings.get(_SKIPPED_VERSION_KEY) or "").strip()


def set_skipped_version(settings: Dict[str, Any], version_str: str) -> None:
    settings[_SKIPPED_VERSION_KEY] = (version_str or "").strip()


def _select_release_assets(assets: Any) -> Tuple[str, str, int, str]:
    """
    Pick the Windows Inno Setup installer (.exe) and optional SHA-256 checksum asset
    from a GitHub Release assets list.
    """
    if not isinstance(assets, list):
        return "", "", 0, ""

    exe_candidates: list[Tuple[int, str, str, int]] = []
    sha_url = ""

    for item in assets:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        dl_url = str(item.get("browser_download_url") or "").strip()
        if not name or not dl_url:
            continue
        low = name.lower()
        size = int(item.get("size") or 0)

        if low.endswith(".exe"):
            # Prefer explicit Inno Setup installers over standalone/portable executables
            priority = 0
            if "setup" in low or "installer" in low:
                priority += 10
            if "zoom2pdf" in low or "zoom-to-pdf" in low or "zoom_to_pdf" in low:
                priority += 5
            exe_candidates.append((priority, name, dl_url, size))
        elif low in ("sha256sums.txt", "sha256sums", "checksums.txt") or low.endswith(".sha256"):
            if not sha_url or "sha256sums" in low:
                sha_url = dl_url

    if not exe_candidates:
        return "", "", 0, sha_url

    exe_candidates.sort(key=lambda row: row[0], reverse=True)
    _, best_name, best_url, best_size = exe_candidates[0]
    return best_name, best_url, best_size, sha_url


def check_for_updates(
    current_version: Optional[str] = None,
    github_url: Optional[str] = None,
    timeout_sec: int = 10,
) -> UpdateCheckResult:
    """Query GitHub Releases API for the latest published release."""
    cur_ver = (current_version or str(getattr(app_version, "__version__", "0.0.0"))).strip()
    api_url = get_latest_release_api_url(github_url)
    if not api_url:
        return UpdateCheckResult(
            status="error",
            current_version=cur_ver,
            error="GitHub repository URL is not configured.",
        )

    req = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"ZoomToPDF/{cur_ver}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        method="GET",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return UpdateCheckResult(status="no_releases", current_version=cur_ver)
        if exc.code == 403:
            return UpdateCheckResult(
                status="error",
                current_version=cur_ver,
                error="GitHub API rate limit exceeded. Please try again later.",
            )
        return UpdateCheckResult(
            status="error",
            current_version=cur_ver,
            error=f"GitHub API returned HTTP {exc.code}.",
        )
    except urllib.error.URLError as exc:
        return UpdateCheckResult(
            status="error",
            current_version=cur_ver,
            error=f"Network error: {exc.reason}",
        )
    except Exception as exc:
        return UpdateCheckResult(
            status="error",
            current_version=cur_ver,
            error=str(exc),
        )

    try:
        data = json.loads(raw_body)
        if not isinstance(data, dict):
            raise ValueError("Unexpected response format from GitHub API.")
    except Exception as exc:
        return UpdateCheckResult(
            status="error",
            current_version=cur_ver,
            error=f"Invalid JSON from GitHub API: {exc}",
        )

    tag_name = str(data.get("tag_name") or "").strip()
    if not tag_name:
        return UpdateCheckResult(status="no_releases", current_version=cur_ver)

    clean_ver = tag_name.lstrip("vV").strip()
    html_url = str(data.get("html_url") or "").strip() or get_releases_page_url(github_url)
    notes = str(data.get("body") or "").strip()
    published_at = str(data.get("published_at") or "").strip()
    inst_name, inst_url, inst_size, sha_url = _select_release_assets(data.get("assets"))

    release = ReleaseInfo(
        version=clean_ver,
        tag_name=tag_name,
        html_url=html_url,
        release_notes=notes,
        published_at=published_at,
        installer_name=inst_name,
        installer_url=inst_url,
        installer_size=inst_size,
        sha256_url=sha_url,
    )

    if is_newer_version(clean_ver, cur_ver):
        return UpdateCheckResult(
            status="update_available",
            current_version=cur_ver,
            release=release,
        )
    return UpdateCheckResult(
        status="up_to_date",
        current_version=cur_ver,
        release=release,
    )


def parse_sha256_manifest(manifest_text: str, target_filename: str) -> str:
    """Extract expected SHA-256 hex digest for target_filename from SHA256SUMS.txt or .sha256."""
    target_low = Path(target_filename).name.lower()
    fallback_single_hash = ""
    non_empty_lines = [ln.strip() for ln in manifest_text.splitlines() if ln.strip()]

    for line in non_empty_lines:
        m = _SHA256_LINE_RE.match(line)
        if m:
            digest = m.group(1).lower()
            fname = Path(m.group(2).strip()).name.lower()
            if fname == target_low:
                return digest
            if not fallback_single_hash and len(non_empty_lines) == 1:
                fallback_single_hash = digest
        elif len(non_empty_lines) == 1 and re.fullmatch(r"[0-9a-fA-F]{64}", line):
            fallback_single_hash = line.lower()

    return fallback_single_hash


def compute_file_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 256)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _sanitize_download_name(name: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._\-]+", "_", base).strip("._")
    return cleaned or "Zoom2PDF_Setup.exe"


def download_and_verify_installer(
    release: ReleaseInfo,
    dest_dir: Optional[Path] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
    timeout_sec: int = 30,
) -> Path:
    """
    Download the Windows installer from GitHub Releases and verify SHA-256 if
    a checksum asset is published alongside the release.
    """
    if not release.installer_url or not release.installer_name:
        raise ValueError("This release does not contain a downloadable Windows installer.")

    parsed = urlparse(release.installer_url)
    if parsed.scheme != "https":
        raise ValueError("Refusing to download installer over a non-HTTPS connection.")

    target_dir = dest_dir or (Path(tempfile.gettempdir()) / "ZoomToPDF_Updates")
    target_dir.mkdir(parents=True, exist_ok=True)

    safe_name = _sanitize_download_name(release.installer_name)
    final_path = target_dir / safe_name
    part_path = target_dir / f"{safe_name}.part"

    cur_ver = str(getattr(app_version, "__version__", "1.0.0"))
    headers = {"User-Agent": f"ZoomToPDF/{cur_ver}"}

    expected_sha256 = ""
    if release.sha256_url:
        sha_req = urllib.request.Request(release.sha256_url, headers=headers, method="GET")
        with urllib.request.urlopen(sha_req, timeout=timeout_sec) as sha_resp:
            manifest_text = sha_resp.read().decode("utf-8", errors="replace")
        expected_sha256 = parse_sha256_manifest(manifest_text, release.installer_name)
        if not expected_sha256:
            raise ValueError(
                f"Checksum file does not contain a SHA-256 entry for {release.installer_name}."
            )

    dl_req = urllib.request.Request(release.installer_url, headers=headers, method="GET")
    downloaded = 0
    try:
        with urllib.request.urlopen(dl_req, timeout=timeout_sec) as resp:
            content_len_raw = resp.headers.get("Content-Length")
            total_bytes = int(content_len_raw) if (content_len_raw and content_len_raw.isdigit()) else release.installer_size
            with part_path.open("wb") as out_fh:
                while True:
                    if is_cancelled is not None and is_cancelled():
                        raise RuntimeError("Download cancelled by user.")
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out_fh.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(downloaded, total_bytes)

        if downloaded <= 0:
            raise RuntimeError("Downloaded installer file is empty.")

        if expected_sha256:
            actual_sha256 = compute_file_sha256(part_path)
            if actual_sha256 != expected_sha256:
                raise ValueError(
                    "Installer SHA-256 checksum mismatch! The downloaded file may be corrupted or tampered with."
                )

        os.replace(str(part_path), str(final_path))
        return final_path
    except Exception:
        part_path.unlink(missing_ok=True)
        raise


def launch_installer(installer_path: Path, silent: bool = False) -> None:
    """
    Launch the downloaded Inno Setup installer.
    Uses ShellExecuteW on Windows so UAC elevation is handled cleanly for Program Files installs.
    """
    resolved = installer_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Installer not found: {resolved}")

    params = "/CLOSEAPPLICATIONS /RESTARTAPPLICATIONS"
    if silent:
        params = f"/SILENT {params}"

    if sys.platform == "win32":
        rc = ctypes.windll.shell32.ShellExecuteW(  # type: ignore[attr-defined]
            None,
            "open",
            str(resolved),
            params,
            str(resolved.parent),
            1,  # SW_SHOWNORMAL
        )
        if int(rc) <= 32:
            raise OSError(f"Windows failed to start installer (ShellExecute code {rc}).")
    else:
        subprocess.Popen([str(resolved)])
