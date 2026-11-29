"""Command-line interface and transcription pipeline orchestration."""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

from .cuda_env import register_cuda_dlls

register_cuda_dlls()

from .config import METHOD_POSTFIXES
from .llm_postprocessor import proofread_transcript_with_llm
from .media_utils import (
    extract_audio,
    extract_date_prefix,
    format_ts,
    get_media_creation_datetime,
)
from .models import TranscriptSegment, VttCue
from .pdf_builder import build_pdf
from .slide_extractor import extract_keyframes
from .slides_context import (
    build_whisper_initial_prompt,
    extract_presentation_context,
    find_sidecar_slides_file,
    replace_keyframes_with_pptx_slides,
)
from .vtt_processor import (
    align_whisper_with_vtt_speakers,
    parse_vtt_cues,
    parse_vtt_transcript,
)
from .whisper_engine import transcribe_audio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe a lecture video (GPU Whisper, Zoom Cloud VTT, or Hybrid) + smart keyframes into a PDF."
    )
    parser.add_argument(
        "video",
        type=Path,
        nargs="?",
        default=None,
        help="Path to input video file (.mp4, .mkv, etc.). Optional if --vtt-file and --no-keyframes are used.",
    )
    parser.add_argument(
        "--mode",
        choices=["whisper", "vtt", "hybrid"],
        default=None,
        help="Transcription mode: whisper, vtt, or hybrid (VTT speakers + Whisper text). Auto-inferred if omitted.",
    )
    parser.add_argument(
        "--vtt-file",
        type=Path,
        default=None,
        help="Path to an existing Zoom WebVTT (.vtt) transcript file",
    )
    parser.add_argument(
        "--slides-file",
        type=Path,
        default=None,
        help="Optional path to lecture slides/notes (.pptx, .docx, .txt, .md) for terminology, slide matching & LLM proofreading",
    )
    parser.add_argument(
        "--llm-provider",
        choices=["none", "gemini", "groq", "openrouter"],
        default="none",
        help="Optional free-tier LLM provider for transcript proofreading (default: none)",
    )
    parser.add_argument(
        "--llm-api-key",
        default=None,
        help="API key for the selected LLM provider (falls back to GEMINI_API_KEY / GROQ_API_KEY / OPENROUTER_API_KEY)",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="Optional override model ID for the selected LLM provider",
    )
    parser.add_argument(
        "--source-url",
        default=None,
        help="Optional Zoom recording URL to embed as a clickable link in the PDF metadata header",
    )
    parser.add_argument(
        "--lecture-date",
        default=None,
        help="Optional lecture date string for the PDF metadata header (default: MP4 creation_time metadata)",
    )
    parser.add_argument(
        "--no-keyframes",
        action="store_true",
        help="Skip video keyframe extraction (produces text-only transcript PDF)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output PDF path (default: <YYYY-MM-DD - ><video_name>_transcript - <Method>.pdf in same folder)",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Optional custom document title for the PDF header",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Base directory for temporary computation files (default: system TEMP)",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="Process only the first N minutes of the video (useful for quick testing)",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="large-v3-turbo",
        help="Whisper model name (default: large-v3-turbo)",
    )
    parser.add_argument(
        "-l",
        "--language",
        default=None,
        help="Force language code (e.g., en, he, ru). Default: auto-detect.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Inference device (default: cuda)",
    )
    parser.add_argument(
        "--compute-type",
        default="int8_float16",
        help="CTranslate2 compute type (default: int8_float16)",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=3,
        help="Beam search width (default: 3)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batched inference size for faster GPU throughput (default: 8)",
    )
    parser.add_argument(
        "--gpu-throttle-ms",
        type=int,
        default=0,
        help="Cooldown pause in ms between transcribed batches to reduce GPU heat/load (default: 0)",
    )
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=3.5,
        help="Seconds between video frame probes (default: 3.5)",
    )
    parser.add_argument(
        "--change-threshold",
        type=float,
        default=0.015,
        help="Fraction of changed screen pixels to trigger new keyframe (default: 0.015)",
    )
    parser.add_argument(
        "--min-gap",
        type=float,
        default=8.0,
        help="Minimum seconds between consecutive keyframes unless major slide flip (default: 8.0)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=120,
        help="Maximum keyframes embedded in PDF (default: 120)",
    )
    parser.add_argument(
        "--camera-filter-level",
        type=float,
        default=50.0,
        help="Speaker webcam rejection sensitivity 0..100 (0=off, 50=default optimal, 100=strictest)",
    )
    parser.add_argument(
        "--keep-camera",
        action="store_true",
        help="Disable automatic filtering of fullscreen speaker camera / webcam frames",
    )
    return parser.parse_args()


def _format_elapsed(seconds: float) -> str:
    """Format elapsed time as 'Xs' for sub-minute durations, 'Xm Ys' otherwise."""
    total = max(0, int(round(seconds)))
    if total < 60:
        return f"{total}s"
    mins, secs = divmod(total, 60)
    return f"{mins}m {secs}s"


def _extract_speaker_names_from_cues(vtt_cues: List[VttCue]) -> List[str]:
    seen = set()
    names: List[str] = []
    for cue in vtt_cues:
        spk = (cue.speaker or "").strip()
        if not spk or spk.startswith("["):
            continue
        low = spk.lower()
        if low not in seen:
            seen.add(low)
            names.append(spk)
    return names


def _extract_llm_model_from_summary(llm_summary: str) -> str:
    """Extract the actual active LLM model ID from 'LLM Proofread (<model>, <N> edits)'."""
    raw = (llm_summary or "").strip()
    if not raw:
        return ""
    m = re.match(r"^LLM Proofread \((.+?),\s*\d+\s+edits?\)$", raw)
    if m:
        return m.group(1).strip()
    return ""


def _sanitize_model_for_filename(model_name: str) -> str:
    """Make an LLM model identifier safe for Windows/POSIX PDF filenames."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "-", (model_name or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .-_")
    return cleaned


def _append_llm_model_to_pdf_path(pdf_path: Path, actual_model: str) -> Path:
    """Append ' (<model>)' before '.pdf' unless already included, ensuring a unique target path."""
    safe_model = _sanitize_model_for_filename(actual_model)
    if not safe_model:
        return pdf_path
    suffix_tag = f"({safe_model})"
    if suffix_tag.lower() in pdf_path.stem.lower():
        return pdf_path

    candidate = pdf_path.with_name(f"{pdf_path.stem} {suffix_tag}{pdf_path.suffix}")
    if candidate == pdf_path or not candidate.exists():
        return candidate

    counter = 1
    while True:
        numbered = pdf_path.with_name(f"{pdf_path.stem} {suffix_tag}_{counter}{pdf_path.suffix}")
        if not numbered.exists():
            return numbered
        counter += 1


def main() -> None:
    args = parse_args()

    video_path: Optional[Path] = args.video.expanduser().resolve() if args.video else None
    vtt_path: Optional[Path] = args.vtt_file.expanduser().resolve() if args.vtt_file else None
    slides_path: Optional[Path] = args.slides_file.expanduser().resolve() if args.slides_file else None

    if video_path is not None and not video_path.exists():
        sys.exit(f"Error: Video file not found: {video_path}")
    if vtt_path is not None and not vtt_path.exists():
        sys.exit(f"Error: VTT transcript file not found: {vtt_path}")
    if slides_path is not None and not slides_path.exists():
        sys.exit(f"Error: Slides/reference file not found: {slides_path}")
    if video_path is None and vtt_path is None:
        sys.exit("Error: Provide either an input video file or --vtt-file.")

    if slides_path is None and video_path is not None:
        slides_path = find_sidecar_slides_file(video_path)

    mode = args.mode
    if mode is None:
        mode = "vtt" if vtt_path is not None else "whisper"

    if mode == "hybrid" and video_path is None:
        sys.exit("Error: Hybrid mode requires an input video file for Whisper audio transcription.")

    primary_src = video_path if video_path is not None else vtt_path
    assert primary_src is not None

    resolved_title = (args.title or "").strip() or primary_src.stem
    slides_context_text = ""
    if slides_path is not None:
        slides_context_text = extract_presentation_context(slides_path)

    media_dt = get_media_creation_datetime(primary_src)
    lecture_date_str = (
        args.lecture_date.strip()
        if (args.lecture_date and args.lecture_date.strip())
        else (media_dt.strftime("%Y-%m-%d %H:%M") if media_dt is not None else "")
    )
    date_prefix = extract_date_prefix(lecture_date_str)

    work_base: Optional[str] = None
    if args.work_dir is not None:
        wb = args.work_dir.expanduser().resolve()
        wb.mkdir(parents=True, exist_ok=True)
        work_base = str(wb)

    max_seconds = (args.max_minutes * 60.0) if (args.max_minutes and args.max_minutes > 0) else None

    t0 = time.perf_counter()
    print(f"Input source: {primary_src}", flush=True)
    if lecture_date_str:
        print(f"Lecture date: {lecture_date_str}", flush=True)
    print(f"Mode        : {mode}", flush=True)
    if vtt_path is not None:
        print(f"VTT file    : {vtt_path}", flush=True)
    if slides_path is not None:
        print(f"Slides file : {slides_path}", flush=True)
    if args.llm_provider and args.llm_provider != "none":
        print(f"LLM check   : {args.llm_provider}", flush=True)
    if max_seconds is not None:
        print(f"Time limit  : first {args.max_minutes:.1f} min ({format_ts(max_seconds)})", flush=True)

    with tempfile.TemporaryDirectory(prefix="lt_job_", dir=work_base) as tmp:
        temp_dir = Path(tmp)
        segments: List[TranscriptSegment] = []
        detected_lang = args.language or "unknown"
        audio_duration = 0.0
        engine_label = ""
        effective_mode = mode

        if effective_mode == "vtt":
            if vtt_path is not None:
                print("[1/4] Using imported Zoom WebVTT transcript (skipping audio extraction)...", flush=True)
                segments, detected_lang, audio_duration = parse_vtt_transcript(
                    vtt_path=vtt_path,
                    max_seconds=max_seconds,
                )
                if len(segments) > 0:
                    if args.language:
                        detected_lang = args.language
                    engine_label = "Zoom Cloud Transcript (WebVTT)"
                elif video_path is not None:
                    print("      [WARN] VTT file contained 0 speech cues — falling back to Local Whisper GPU...", flush=True)
                    effective_mode = "whisper"
                else:
                    engine_label = "Zoom Cloud Transcript (WebVTT - empty)"
            elif video_path is not None:
                print("      [WARN] No VTT file provided — falling back to Local Whisper GPU...", flush=True)
                effective_mode = "whisper"

        if effective_mode == "hybrid":
            assert video_path is not None
            vtt_cues: List[VttCue] = []
            vtt_lang = "en"
            vtt_dur = 0.0
            if vtt_path is not None:
                print(f"[1/4] Parsing Zoom VTT speaker timeline ({vtt_path.name}) + extracting audio...", flush=True)
                vtt_cues, vtt_lang, vtt_dur = parse_vtt_cues(vtt_path=vtt_path, max_seconds=max_seconds)
                print("      Loaded VTT speaker timeline for hybrid alignment.", flush=True)
            else:
                print("[1/4] No VTT file available — hybrid mode falling back to Local Whisper GPU...", flush=True)

            wav_path = temp_dir / "audio.wav"
            extract_audio(video_path, wav_path, max_seconds=max_seconds)

            whisper_prompt = build_whisper_initial_prompt(
                context_text=slides_context_text,
                lecture_title=resolved_title,
                speaker_names=_extract_speaker_names_from_cues(vtt_cues),
            )

            whisper_segs, w_lang, w_dur = transcribe_audio(
                wav_path=wav_path,
                model_name=args.model,
                language=args.language,
                device=args.device,
                compute_type=args.compute_type,
                beam_size=args.beam_size,
                batch_size=args.batch_size,
                gpu_throttle_ms=args.gpu_throttle_ms,
                word_timestamps=bool(vtt_cues),
                initial_prompt=whisper_prompt,
            )
            detected_lang = args.language or (w_lang if w_lang != "unknown" else vtt_lang)
            audio_duration = max(w_dur, vtt_dur)

            if vtt_cues:
                segments = align_whisper_with_vtt_speakers(whisper_segs, vtt_cues)
                engine_label = f"Hybrid (Zoom VTT Speakers + Whisper {args.model})"
            else:
                effective_mode = "whisper"
                segments = whisper_segs
                engine_label = f"Whisper ({args.model})"

        if effective_mode == "whisper" and not segments:
            assert video_path is not None
            wav_path = temp_dir / "audio.wav"
            print("[1/4] Extracting & normalizing 16 kHz mono audio with ffmpeg...", flush=True)
            extract_audio(video_path, wav_path, max_seconds=max_seconds)

            whisper_prompt = build_whisper_initial_prompt(
                context_text=slides_context_text,
                lecture_title=resolved_title,
            )

            segments, detected_lang, audio_duration = transcribe_audio(
                wav_path=wav_path,
                model_name=args.model,
                language=args.language,
                device=args.device,
                compute_type=args.compute_type,
                beam_size=args.beam_size,
                batch_size=args.batch_size,
                gpu_throttle_ms=args.gpu_throttle_ms,
                initial_prompt=whisper_prompt,
            )
            engine_label = f"Whisper ({args.model})"

        method_postfix = METHOD_POSTFIXES.get(effective_mode, "Whisper GPU")
        if args.output:
            output_pdf = args.output.expanduser().resolve()
        else:
            stem = primary_src.stem
            if date_prefix and not stem.startswith(date_prefix):
                base_name = f"{date_prefix} - {stem}"
            else:
                base_name = stem
            output_pdf = primary_src.with_name(f"{base_name}_transcript - {method_postfix}.pdf")
        print(f"Output PDF  : {output_pdf}", flush=True)

        if video_path is not None and not args.no_keyframes:
            cam_level = 0.0 if args.keep_camera else max(0.0, min(100.0, float(args.camera_filter_level)))
            keyframes, video_duration = extract_keyframes(
                video_path=video_path,
                temp_dir=temp_dir,
                sample_interval=args.sample_interval,
                change_threshold=args.change_threshold,
                min_gap=args.min_gap,
                max_frames=args.max_frames,
                filter_camera=(not args.keep_camera and cam_level > 0.0),
                camera_filter_level=cam_level,
                max_duration_sec=max_seconds,
                use_cuda_decode=(args.device == "cuda"),
            )
            if keyframes and slides_path is not None and slides_path.suffix.lower() == ".pptx":
                keyframes = replace_keyframes_with_pptx_slides(
                    keyframes=keyframes,
                    pptx_path=slides_path,
                    work_dir=temp_dir,
                )
        else:
            print("[3/4] Skipping keyframe extraction.", flush=True)
            keyframes, video_duration = [], 0.0

        if args.llm_provider and args.llm_provider != "none" and segments:
            segments, llm_summary = proofread_transcript_with_llm(
                segments=segments,
                provider=args.llm_provider,
                api_key=args.llm_api_key,
                model=args.llm_model,
                lecture_title=resolved_title,
                slides_text=slides_context_text,
                keyframes=keyframes,
            )
            if llm_summary:
                engine_label = f"{engine_label} + {llm_summary}"
                actual_llm_model = _extract_llm_model_from_summary(llm_summary)
                if actual_llm_model:
                    output_pdf = _append_llm_model_to_pdf_path(output_pdf, actual_llm_model)

        print(f"Final PDF   : {output_pdf}", flush=True)

        duration = max(audio_duration, video_duration)
        build_pdf(
            output_pdf=output_pdf,
            source_label=primary_src.name,
            keyframes=keyframes,
            segments=segments,
            detected_lang=detected_lang,
            duration=duration,
            transcript_engine_label=engine_label,
            doc_title=args.title,
            source_url=args.source_url,
            lecture_date=lecture_date_str,
        )

    elapsed = time.perf_counter() - t0
    size_mb = output_pdf.stat().st_size / (1024 * 1024)
    print(f"\nDone in {_format_elapsed(elapsed)} -> {output_pdf} ({size_mb:.2f} MB)", flush=True)