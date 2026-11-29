"""Local GPU/CPU speech transcription engine powered by faster-whisper."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from faster_whisper import BatchedInferencePipeline, WhisperModel

from .media_utils import format_ts, load_wav_float32
from .models import TranscriptSegment, WordTimestamp


def transcribe_audio(
    wav_path: Path,
    model_name: str,
    language: Optional[str],
    device: str,
    compute_type: str,
    beam_size: int = 3,
    batch_size: int = 8,
    gpu_throttle_ms: int = 0,
    cpu_threads: int = 4,
    word_timestamps: bool = False,
    initial_prompt: Optional[str] = None,
) -> Tuple[List[TranscriptSegment], str, float]:
    """
    Transcribe WAV audio using BatchedInferencePipeline + VAD filtering.
    Disables condition_on_previous_text to eliminate hallucination loops on pauses.
    When word_timestamps=True, populates TranscriptSegment.words for exact speaker alignment.
    When initial_prompt is provided (e.g. terms from .pptx slides & Zoom speakers), passes it
    to Whisper to improve spelling of rare proper nouns and domain terminology.
    """
    clean_prompt = " ".join((initial_prompt or "").split()).strip()
    print(f"[2/4] Loading Whisper model '{model_name}'...", flush=True)
    try:
        base_model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
    except Exception as exc:
        if device == "cuda":
            print(f"      CUDA init failed ({exc}). Falling back to CPU...", flush=True)
            base_model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=cpu_threads)
            device = "cpu"
        else:
            raise

    audio_array = load_wav_float32(wav_path)
    effective_batch = max(1, batch_size if device == "cuda" else min(4, batch_size))

    print("[2/4] Transcribing speech...", flush=True)

    batched_model = BatchedInferencePipeline(model=base_model)
    transcribe_kwargs: Dict[str, Any] = {
        "language": language,
        "batch_size": effective_batch,
        "beam_size": beam_size,
        "vad_filter": True,
        "vad_parameters": {
            "min_silence_duration_ms": 500,
            "speech_pad_ms": 250,
        },
        "condition_on_previous_text": False,
        "repetition_penalty": 1.08,
        "word_timestamps": word_timestamps,
    }
    if clean_prompt:
        transcribe_kwargs["initial_prompt"] = clean_prompt

    segments_gen, info = batched_model.transcribe(audio_array, **transcribe_kwargs)

    duration = float(info.duration or (len(audio_array) / 16000.0))
    detected_lang = info.language or (language or "unknown")
    print(
        f"      Language: {detected_lang.upper()} | Duration: {format_ts(duration)}",
        flush=True,
    )

    segments: List[TranscriptSegment] = []
    total_words = 0
    last_printed_pct = -5
    throttle_sec = max(0.0, gpu_throttle_ms / 1000.0)

    for seg in segments_gen:
        text = seg.text.strip()
        if text:
            seg_words: List[WordTimestamp] = []
            if word_timestamps and getattr(seg, "words", None):
                for w in seg.words:
                    raw_word = str(getattr(w, "word", ""))
                    if not raw_word.strip():
                        continue
                    w_start = float(w.start) if w.start is not None else float(seg.start)
                    w_end = float(w.end) if w.end is not None else max(w_start, float(seg.end))
                    if w_end < w_start:
                        w_end = w_start
                    seg_words.append(WordTimestamp(start=w_start, end=w_end, word=raw_word))
                total_words += len(seg_words)
            segments.append(
                TranscriptSegment(
                    start=float(seg.start),
                    end=float(seg.end),
                    text=text,
                    words=seg_words,
                )
            )
        if throttle_sec > 0.0:
            time.sleep(throttle_sec)
        if duration > 0:
            pct = int((seg.end / duration) * 100)
            if pct >= last_printed_pct + 5:
                last_printed_pct = (pct // 5) * 5
                print(
                    f"      Progress: {min(100, last_printed_pct):3d}% "
                    f"({format_ts(seg.end)} / {format_ts(duration)})",
                    flush=True,
                )

    if total_words:
        print(f"      Transcribed {len(segments)} segments ({total_words} timed words).", flush=True)
    else:
        print(f"      Transcribed {len(segments)} segments.", flush=True)
    return segments, detected_lang, duration