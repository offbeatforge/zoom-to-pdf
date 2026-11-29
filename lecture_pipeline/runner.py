"""Pipeline orchestration, worker-thread logic, and subprocess management."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Optional

from .config import (
    DEFAULT_CAMERA_FILTER_LEVEL,
    LLM_PROVIDER_ENV_VARS,
    METHOD_POSTFIXES,
    get_project_root,
    get_writable_root,
)
from .settings_store import mask_secret

EmitFn = Callable[[str, str], None]

# --- Active subprocess tracking (module-level state) ---

_active_proc: Optional[subprocess.Popen] = None
_active_proc_lock = threading.Lock()


def set_active_proc(proc: Optional[subprocess.Popen]) -> None:
    global _active_proc
    with _active_proc_lock:
        _active_proc = proc


def get_active_proc() -> Optional[subprocess.Popen]:
    with _active_proc_lock:
        return _active_proc


def terminate_active_process() -> None:
    """Kill the currently running transcriber subprocess (if any)."""
    proc = get_active_proc()
    if proc is None or proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
                timeout=5,
            )
        else:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except Exception:
                proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


# --- Command builder ---

def _build_worker_cmd(transcriber_args: list[str]) -> list[str]:
    """
    Build the subprocess command line for the transcriber.
    - Frozen (.exe): [sys.executable, "--worker-cli", *args]
    - Dev:          [python.exe, "-u", transcribe_lecture.py, *args]
    """
    if getattr(sys, "frozen", False):
        return [sys.executable, "--worker-cli", *transcriber_args]

    script_dir = get_project_root()
    transcriber_script = script_dir / "transcribe_lecture.py"
    if not transcriber_script.exists():
        raise FileNotFoundError(f"Transcriber script not found: {transcriber_script}")

    py_exe = Path(sys.executable)
    if py_exe.name.lower() == "pythonw.exe":
        candidate_py = py_exe.with_name("python.exe")
        if candidate_py.exists():
            py_exe = candidate_py
    return [str(py_exe), "-u", str(transcriber_script), *transcriber_args]


# --- Transcriber subprocess (former app_gui._run_transcriber) ---

def run_transcriber(
    source_mp4: Path,
    output_pdf: Path,
    doc_title: str,
    work_dir: Path,
    method_code: str,
    model_name: str,
    lang_code: Optional[str],
    profile_cfg: Dict[str, str],
    emit: EmitFn,
    is_cancelled: Callable[[], bool] = lambda: False,
    cam_filter_level: int = DEFAULT_CAMERA_FILTER_LEVEL,
    vtt_file: Optional[Path] = None,
    slides_file: Optional[Path] = None,
    llm_provider: str = "none",
    llm_api_key: str = "",
    llm_model: str = "",
    source_url: Optional[str] = None,
    lecture_date: Optional[str] = None,
    prog_start: int = 35,
    prog_span: int = 45,
) -> Path:
    """Launch the transcriber worker as a subprocess and stream its progress back via `emit`."""
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    secrets_to_mask = (llm_api_key,) if llm_api_key else ()

    if method_code == "hybrid" and vtt_file is not None:
        status_msg = "Building Hybrid PDF (Zoom VTT speakers + Whisper GPU)..."
    elif method_code == "vtt" and vtt_file is not None:
        status_msg = "Building PDF from Zoom VTT + slides..."
    else:
        status_msg = "Transcribing speech & extracting slides..."

    emit("status", status_msg)
    emit("log", f"Generating PDF: {output_pdf.name}")

    args: list[str] = [
        str(source_mp4),
        "--mode", method_code,
        "-o", str(output_pdf),
        "--title", doc_title,
        "--work-dir", str(work_dir),
        "--model", model_name,
        "--device", profile_cfg["device"],
        "--compute-type", profile_cfg["compute_type"],
        "--beam-size", profile_cfg["beam_size"],
        "--batch-size", profile_cfg["batch_size"],
        "--gpu-throttle-ms", profile_cfg["gpu_throttle_ms"],
        "--camera-filter-level", str(cam_filter_level),
    ]
    if vtt_file is not None:
        args.extend(["--vtt-file", str(vtt_file)])
    if slides_file is not None:
        args.extend(["--slides-file", str(slides_file)])
    if llm_provider and llm_provider != "none":
        args.extend(["--llm-provider", llm_provider])
        if llm_model:
            args.extend(["--llm-model", llm_model])
    if source_url:
        args.extend(["--source-url", source_url])
    if lecture_date:
        args.extend(["--lecture-date", lecture_date])
    if lang_code:
        args.extend(["--language", lang_code])

    cmd = _build_worker_cmd(args)

    child_env = os.environ.copy()
    child_env["PYTHONIOENCODING"] = "utf-8"
    child_env["PYTHONUTF8"] = "1"
    if llm_provider and llm_provider != "none" and llm_api_key:
        target_env = LLM_PROVIDER_ENV_VARS.get(llm_provider.strip().lower())
        if target_env:
            child_env[target_env] = llm_api_key

    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        cmd,
        cwd=str(get_project_root()),
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )
    set_active_proc(proc)

    resolved_output_pdf = output_pdf
    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            if is_cancelled():
                break
            line = mask_secret(raw_line.strip(), secrets_to_mask)
            if not line:
                continue
            emit("log", f"      {line}")
            if line.startswith("Final PDF"):
                _, _, pdf_raw = line.partition(":")
                cand_pdf = Path(pdf_raw.strip())
                if cand_pdf.name:
                    resolved_output_pdf = cand_pdf
            m = re.search(r"Progress:\s*(\d+)%", line)
            if m:
                pct = int(m.group(1))
                emit("progress", str(prog_start + int((pct / 100.0) * prog_span)))
            elif line.startswith("[3/4]"):
                emit("progress", str(prog_start + prog_span + 2))
            elif line.startswith("[3.5/4]"):
                emit("status", "Proofreading transcript with LLM...")
                emit("progress", str(prog_start + prog_span + 5))
            elif line.startswith("[4/4]"):
                emit("status", "Assembling final PDF...")
                emit("progress", str(prog_start + prog_span + 8))
        proc.wait()
    finally:
        set_active_proc(None)

    if is_cancelled():
        raise RuntimeError("Cancelled by user.")
    if proc.returncode != 0 or not resolved_output_pdf.exists():
        raise RuntimeError("Transcription failed. Review the log details above.")

    return resolved_output_pdf


# --- Pipeline orchestrator (former app_gui._run_worker) ---

def run_pipeline(
    source_mode: str,
    method_code: str,
    zoom_url: str,
    local_video_str: str,
    custom_name_raw: str,
    slides_file_path: Optional[Path],
    video_target_dir: Path,
    pdf_target_dir: Path,
    model_name: str,
    lang_code: Optional[str],
    profile_cfg: Dict[str, str],
    video_q_cfg: Dict[str, str],
    audio_q_cfg: Dict[str, str],
    cam_filter_level: int,
    llm_cfg: Dict[str, str],
    llm_api_key: str,
    emit: EmitFn,
    is_cancelled: Callable[[], bool] = lambda: False,
) -> None:
    """
    Top-level orchestration entry point for a pipeline run.
    Emits "done" / "error" through `emit` at the end (matching the GUI log-queue protocol).
    """
    # Lazy imports: keep cold-start of the GUI free of cv2 / numpy / PIL / faster_whisper chains.
    from .media_utils import (
        extract_clean_title,
        format_dated_base_name,
        resolve_lecture_datetime,
        sanitize_filename,
        unique_path,
    )
    from .slides_context import find_sidecar_slides_file

    secrets_to_mask = (llm_api_key,) if llm_api_key else ()

    try:
        work_dir = get_writable_root() / ".work"
        work_dir.mkdir(parents=True, exist_ok=True)

        llm_provider = llm_cfg.get("code", "none")
        llm_model = llm_cfg.get("model", "")

        if source_mode == "local":
            local_src = Path(local_video_str).expanduser().resolve()
            auto_title = extract_clean_title(local_src.stem, "") or sanitize_filename(local_src.stem)
            if not auto_title:
                auto_title = f"Lecture_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

            custom_clean = sanitize_filename(custom_name_raw)
            title = custom_clean if custom_clean else auto_title
            doc_title = custom_name_raw.strip() if custom_name_raw.strip() else title

            effective_slides = slides_file_path or find_sidecar_slides_file(local_src)
            if effective_slides is not None:
                emit("log", f"[0/1] Using presentation/notes context: {effective_slides.name}")

            local_vtt: Optional[Path] = None
            effective_mode = method_code
            if method_code in ("vtt", "hybrid"):
                candidate_vtt = local_src.with_suffix(".vtt")
                if candidate_vtt.exists():
                    local_vtt = candidate_vtt
                    emit("log", f"[1/1] Found sidecar VTT file: {local_vtt.name}")
                else:
                    effective_mode = "whisper"
                    emit(
                        "log",
                        f"[1/1] No matching sidecar VTT file ({candidate_vtt.name}) next to local video — falling back to Local Whisper GPU...",
                    )

            lecture_date_str, date_prefix = resolve_lecture_datetime(local_src)
            dated_base = format_dated_base_name(title, date_prefix)
            method_postfix = METHOD_POSTFIXES.get(effective_mode, "Whisper GPU")
            base_pdf = unique_path(pdf_target_dir / f"{dated_base}_transcript - {method_postfix}.pdf")

            emit("log", f"      Transcribing local video: {local_src.name}")
            if lecture_date_str:
                emit("log", f"      Lecture media date: {lecture_date_str}")
            emit("log", f"      Lecture title: {doc_title}")
            emit("progress", "10")

            final_pdf = run_transcriber(
                source_mp4=local_src,
                output_pdf=base_pdf,
                doc_title=doc_title,
                work_dir=work_dir,
                method_code=effective_mode,
                model_name=model_name,
                lang_code=lang_code,
                profile_cfg=profile_cfg,
                emit=emit,
                is_cancelled=is_cancelled,
                cam_filter_level=cam_filter_level,
                vtt_file=local_vtt,
                slides_file=effective_slides,
                llm_provider=llm_provider,
                llm_api_key=llm_api_key,
                llm_model=llm_model,
                source_url=None,
                lecture_date=lecture_date_str,
                prog_start=12,
                prog_span=78,
            )

            emit("log", "\n=== COMPLETED ===")
            emit("log", f"Source : {local_src}")
            emit("log", f"PDF    : {final_pdf}")
            emit(
                "done",
                f"Local video transcription finished!\n\nTranscript PDF: {final_pdf.name}",
            )
            return

        # --- Zoom mode ---
        from .zoom_capture import (
            capture_zoom_assets,
            download_mp4_with_curl,
            finalize_output_video,
        )

        emit("progress", "6")
        if slides_file_path is not None:
            emit("log", f"      Using presentation/notes context: {slides_file_path.name}")

        want_vtt = method_code in ("vtt", "hybrid")
        mp4_url, headers, auto_title, vtt_body, zoom_page_dt = capture_zoom_assets(
            zoom_url=zoom_url,
            emit=emit,
            capture_vtt=want_vtt,
        )

        custom_clean = sanitize_filename(custom_name_raw)
        title = custom_clean if custom_clean else auto_title
        doc_title = custom_name_raw.strip() if custom_name_raw.strip() else title
        emit("log", f"      Using lecture name: {title}")

        needs_reencode = (
            video_q_cfg["mode"] != "copy" or audio_q_cfg["mode"] != "copy"
        )

        with tempfile.TemporaryDirectory(prefix="dl_stage_", dir=str(work_dir)) as dl_tmp:
            tmp_dir_path = Path(dl_tmp)
            stage_mp4 = tmp_dir_path / f"{title}_stage.mp4"

            vtt_stage_path: Optional[Path] = None
            effective_mode = method_code
            if want_vtt:
                if vtt_body:
                    vtt_stage_path = tmp_dir_path / f"{title}.vtt"
                    vtt_stage_path.write_text(vtt_body, encoding="utf-8")
                    emit(
                        "log",
                        f"      Zoom Cloud Transcript (WebVTT) captured ({len(vtt_body):,} chars).",
                    )
                else:
                    effective_mode = "whisper"
                    emit(
                        "log",
                        "      Zoom Cloud Transcript not available for this recording — falling back to Local Whisper GPU.",
                    )

            emit("progress", "14")
            download_mp4_with_curl(mp4_url, headers, stage_mp4, emit=emit)

            lecture_date_str, date_prefix = resolve_lecture_datetime(stage_mp4, zoom_page_dt=zoom_page_dt)
            if lecture_date_str:
                emit("log", f"      Detected lecture recording date: {lecture_date_str}")

            dated_base = format_dated_base_name(title, date_prefix)
            method_postfix = METHOD_POSTFIXES.get(effective_mode, "Whisper GPU")
            final_mp4 = unique_path(video_target_dir / f"{dated_base}.mp4")
            base_pdf = unique_path(pdf_target_dir / f"{dated_base}_transcript - {method_postfix}.pdf")

            emit("progress", "32")
            final_pdf = run_transcriber(
                source_mp4=stage_mp4,
                output_pdf=base_pdf,
                doc_title=doc_title,
                work_dir=work_dir,
                method_code=effective_mode,
                model_name=model_name,
                lang_code=lang_code,
                profile_cfg=profile_cfg,
                emit=emit,
                is_cancelled=is_cancelled,
                cam_filter_level=cam_filter_level,
                vtt_file=vtt_stage_path,
                slides_file=slides_file_path,
                llm_provider=llm_provider,
                llm_api_key=llm_api_key,
                llm_model=llm_model,
                source_url=zoom_url,
                lecture_date=lecture_date_str,
                prog_start=35,
                prog_span=45,
            )

            emit("progress", "90")
            if needs_reencode:
                finalize_output_video(
                    raw_mp4=stage_mp4,
                    final_mp4=final_mp4,
                    video_q_cfg=video_q_cfg,
                    audio_q_cfg=audio_q_cfg,
                    use_nvenc=(profile_cfg["device"] == "cuda"),
                    emit=emit,
                )
            else:
                emit("log", "[4/4] Keeping original video & audio streams (no re-encode needed).")
                final_mp4.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(stage_mp4), str(final_mp4))

            final_vtt: Optional[Path] = None
            if vtt_stage_path is not None and vtt_stage_path.exists():
                final_vtt = final_mp4.with_suffix(".vtt")
                final_vtt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(vtt_stage_path), str(final_vtt))
                emit("log", f"      Saved sidecar VTT next to video: {final_vtt.name}")

        emit("log", "\n=== COMPLETED ===")
        emit("log", f"Video : {final_mp4}")
        if final_vtt is not None:
            emit("log", f"VTT   : {final_vtt}")
        emit("log", f"PDF   : {final_pdf}")
        emit(
            "done",
            f"Lecture processing finished!\n\nVideo: {final_mp4.name}\nTranscript PDF: {final_pdf.name}",
        )
    except Exception as exc:
        if not is_cancelled():
            safe_err = mask_secret(str(exc), secrets_to_mask)
            emit("log", f"\n[ERROR] {safe_err}")
            emit("error", safe_err)
