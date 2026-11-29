"""Zoom WebVTT parsing, Hebrew speaker name correction, and Hybrid VTT+Whisper alignment."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

from .config import AUDIO_SHARED_RE, HEBREW_CHAR_RE, HEBREW_SPAN_RE, format_ts
from .models import TranscriptSegment, VttCue, WordTimestamp


def fix_reversed_hebrew_speaker(speaker: str) -> str:
    """
    Convert visually reversed Hebrew speaker names exported by Zoom WebVTT
    back into logical reading order (e.g. 'וזח לבוי' -> 'יובל חזן').
    """
    cleaned = speaker.strip()
    if not cleaned or not HEBREW_CHAR_RE.search(cleaned):
        return cleaned

    def _reverse_hebrew_match(match: re.Match[str]) -> str:
        return match.group(0)[::-1]

    return HEBREW_SPAN_RE.sub(_reverse_hebrew_match, cleaned)


def clean_vtt_cue_text(raw_joined: str) -> Tuple[str, str]:
    """
    Normalize a raw VTT cue into (speaker_label, body_text).
    - Converts '<v Speaker>Text</v>' and 'Speaker: Text' into structured speaker + text
    - Replaces 'Audio shared by <Name>:' with compact '[Video Audio]'
    - Fixes visually reversed Hebrew speaker names
    """
    text = raw_joined.strip()
    v_match = re.match(r"^<v\s+([^>]+)>(.*)$", text, flags=re.IGNORECASE | re.DOTALL)
    if v_match:
        spk = v_match.group(1).strip()
        body = re.sub(r"</?[^>]+>", "", v_match.group(2)).strip()
        text = f"{spk}: {body}" if spk else body
    else:
        text = re.sub(r"<[^>]+>", "", text).strip()

    if not text:
        return "", ""

    m_shared = AUDIO_SHARED_RE.match(text)
    if m_shared:
        return "[Video Audio]", m_shared.group(1).strip()

    if ":" in text:
        possible_spk, rest = text.split(":", 1)
        spk_clean = possible_spk.strip()
        if 1 <= len(spk_clean) <= 48 and len(spk_clean.split()) <= 6:
            if re.match(r"^Audio\s+shared\s+by\b", spk_clean, flags=re.IGNORECASE):
                return "[Video Audio]", rest.strip()
            fixed_spk = fix_reversed_hebrew_speaker(spk_clean)
            return fixed_spk, rest.strip()

    return "", text


def parse_vtt_timestamp(ts_str: str) -> float:
    """Parse HH:MM:SS.mmm or MM:SS.mmm into seconds."""
    cleaned = ts_str.strip().replace(",", ".")
    parts = cleaned.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60.0 + float(parts[1])
    return float(cleaned)


def parse_vtt_cues(
    vtt_path: Path,
    max_seconds: Optional[float] = None,
) -> Tuple[List[VttCue], str, float]:
    """Parse raw WebVTT cues with normalized speaker labels and timestamps."""
    raw_text = vtt_path.read_text(encoding="utf-8-sig", errors="replace")
    time_re = re.compile(
        r"(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3})\s*-->\s*(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{3})"
    )

    cues: List[VttCue] = []
    max_end = 0.0
    cur_start: Optional[float] = None
    cur_end: float = 0.0
    cur_lines: List[str] = []

    def flush_cue() -> None:
        nonlocal max_end, cur_start, cur_end, cur_lines
        if cur_start is None or not cur_lines:
            cur_start = None
            cur_lines = []
            return

        if max_seconds is None or max_seconds <= 0 or cur_start <= max_seconds:
            joined = " ".join(cur_lines)
            speaker, body = clean_vtt_cue_text(joined)
            if speaker or body:
                cues.append(VttCue(start=cur_start, end=cur_end, speaker=speaker, text=body))
                if cur_end > max_end:
                    max_end = cur_end

        cur_start = None
        cur_lines = []

    for raw_ln in raw_text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ln.upper().startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue

        m_ts = time_re.search(ln)
        if m_ts:
            flush_cue()
            cur_start = parse_vtt_timestamp(m_ts.group(1))
            cur_end = parse_vtt_timestamp(m_ts.group(2))
            continue

        if cur_start is not None:
            if ln.isdigit() and cur_lines:
                continue
            cur_lines.append(ln)

    flush_cue()

    sample_chars = "".join(c.text for c in cues[:40])
    cyr = sum(1 for ch in sample_chars if "\u0400" <= ch <= "\u04FF")
    heb = sum(1 for ch in sample_chars if "\u0590" <= ch <= "\u05FF")
    if heb > 15 and heb > cyr:
        det_lang = "he"
    elif cyr > 15:
        det_lang = "ru"
    else:
        det_lang = "en"

    return cues, det_lang, max_end


def parse_vtt_transcript(
    vtt_path: Path,
    max_seconds: Optional[float] = None,
) -> Tuple[List[TranscriptSegment], str, float]:
    """
    Parse a Zoom WebVTT (.vtt) transcript file into TranscriptSegments,
    cleaning Hebrew speaker names, replacing 'Audio shared by ...' with '[Video Audio]:',
    and avoiding repeated speaker tags on consecutive cues by the same speaker.
    """
    print(f"[1/4] Parsing Zoom Cloud VTT transcript: {vtt_path.name}...", flush=True)
    cues, det_lang, max_end = parse_vtt_cues(vtt_path=vtt_path, max_seconds=max_seconds)

    segments: List[TranscriptSegment] = []
    last_speaker = ""
    for cue in cues:
        spk = cue.speaker.strip()
        body = cue.text.strip()
        if spk:
            if spk == last_speaker and body:
                formatted = body
            else:
                last_speaker = spk
                formatted = f"{spk}: {body}" if body else f"{spk}:"
        else:
            formatted = body

        if formatted:
            segments.append(TranscriptSegment(start=cue.start, end=cue.end, text=formatted))

    print(
        f"      Parsed {len(segments)} speech cues | Duration: {format_ts(max_end)}",
        flush=True,
    )
    return segments, det_lang, max_end


def _build_speaker_turns(vtt_cues: List[VttCue]) -> List[VttCue]:
    """Merge consecutive VTT cues by the same speaker into continuous turns."""
    turns: List[VttCue] = []
    active_spk = ""
    for cue in sorted(vtt_cues, key=lambda c: (c.start, c.end)):
        spk = cue.speaker.strip() or active_spk
        if spk:
            active_spk = spk
        if not spk:
            continue
        if turns and turns[-1].speaker == spk and (cue.start - turns[-1].end) <= 1.5:
            turns[-1].end = max(turns[-1].end, cue.end)
        else:
            turns.append(VttCue(start=cue.start, end=max(cue.start, cue.end), speaker=spk, text=""))
    return turns


def _ends_sentence(word_text: str) -> bool:
    stripped = word_text.strip().rstrip("\"')]}»”’")
    return bool(stripped) and stripped[-1] in ".?!"


def _join_word_tokens(words: List[WordTimestamp]) -> str:
    """Reconstruct natural text from Whisper WordTimestamp tokens."""
    if not words:
        return ""
    parts: List[str] = []
    for w in words:
        tok = w.word
        if not tok:
            continue
        if parts and not tok[0].isspace() and not parts[-1][-1].isspace():
            if tok[0] not in ".,!?;:)]}\"'’”»-":
                parts.append(" ")
        parts.append(tok)
    return re.sub(r"\s{2,}", " ", "".join(parts)).strip()


def _snap_sentences_across_stream(
    words: List[WordTimestamp],
    speakers: List[str],
) -> List[str]:
    """
    Reconcile Zoom VTT speaker-switch latency (~0.3-1.2s) and crosstalk fragmentation
    against Whisper sentence boundaries globally across all words.

    Fixes:
      - 1-3 word leading/trailing leaks across fast speaker transitions (e.g. 'Thank / you.', 'Saudi / Arabia')
      - Word-by-word alternating crosstalk splits inside a single continuous sentence
      - 1-2 word mid-utterance micro-interruptions between identical speaker turns (A -> B -> A)
    """
    n = len(words)
    if n < 2:
        return list(speakers)

    out = list(speakers)

    # Split global word stream into sentence spans (by terminal punctuation or >= 1.4s silence)
    sent_spans: List[Tuple[int, int]] = []
    s_start = 0
    for idx in range(n):
        is_last = idx == n - 1
        pause_after = (not is_last) and ((words[idx + 1].start - words[idx].end) >= 1.4)
        if is_last or _ends_sentence(words[idx].word) or pause_after:
            sent_spans.append((s_start, idx))
            s_start = idx + 1

    # Pass 1: Consolidate mid-sentence boundary leaks and crosstalk ping-pong
    for s_idx, (a, b) in enumerate(sent_spans):
        if a >= b:
            continue

        runs: List[Tuple[str, int, int]] = []
        cur_spk = out[a]
        run_start = a
        for k in range(a + 1, b + 1):
            if out[k] != cur_spk:
                runs.append((cur_spk, run_start, k - 1))
                cur_spk = out[k]
                run_start = k
        runs.append((cur_spk, run_start, b))

        if len(runs) < 2:
            continue

        prev_spk = out[sent_spans[s_idx - 1][1]] if s_idx > 0 else ""
        next_spk = out[sent_spans[s_idx + 1][0]] if s_idx + 1 < len(sent_spans) else ""

        # Case A: Crosstalk fragmentation (3+ speaker switches inside a single continuous sentence)
        if len(runs) >= 3:
            max_internal_gap = max(
                (words[runs[r_i + 1][1]].start - words[runs[r_i][2]].end)
                for r_i in range(len(runs) - 1)
            )
            if max_internal_gap < 0.85:
                word_counts: Counter[str] = Counter()
                dur_sums: Counter[str] = Counter()
                for spk_r, rs, re_i in runs:
                    if not spk_r:
                        continue
                    word_counts[spk_r] += (re_i - rs + 1)
                    dur_sums[spk_r] += max(0.05, words[re_i].end - words[rs].start)
                if word_counts:
                    dominant_spk = max(
                        word_counts.keys(),
                        key=lambda s: (word_counts[s], dur_sums[s], 1 if s in (prev_spk, next_spk) else 0),
                    )
                    for k in range(a, b + 1):
                        out[k] = dominant_spk
                    continue

        # Case B: Single switch inside the sentence (VTT transition lag)
        if len(runs) != 2:
            continue

        (spk_left, l_start, l_end), (spk_right, r_start, r_end) = runs
        if not spk_left or not spk_right or spk_left == spk_right:
            continue

        split_gap = words[r_start].start - words[l_end].end
        if split_gap >= 0.85:
            continue

        left_count = l_end - l_start + 1
        right_count = r_end - r_start + 1

        if left_count >= 5 and right_count >= 5:
            continue

        left_dur = max(0.05, words[l_end].end - words[l_start].start)
        right_dur = max(0.05, words[r_end].end - words[r_start].start)

        chosen_spk: Optional[str] = None

        if spk_left != prev_spk and spk_right == next_spk and right_count <= 4:
            chosen_spk = spk_left
        elif spk_left == prev_spk and spk_right != next_spk and left_count <= 4:
            chosen_spk = spk_right
        elif min(left_count, right_count) <= 3:
            if right_count > left_count:
                chosen_spk = spk_right
            elif left_count > right_count:
                chosen_spk = spk_left
            else:
                if spk_left == prev_spk and spk_right != next_spk:
                    chosen_spk = spk_left
                elif spk_right == next_spk and spk_left != prev_spk:
                    chosen_spk = spk_right
                else:
                    chosen_spk = spk_right if right_dur > left_dur else spk_left

        if chosen_spk:
            for k in range(a, b + 1):
                out[k] = chosen_spk

    # Pass 2: Smooth 1-2 word stray islands sandwiched inside a single speaker's turn (A -> B -> A)
    global_runs: List[List[object]] = []
    cur_s = out[0]
    g_start = 0
    for idx in range(1, n):
        if out[idx] != cur_s:
            global_runs.append([cur_s, g_start, idx - 1])
            cur_s = out[idx]
            g_start = idx
    global_runs.append([cur_s, g_start, n - 1])

    for r_idx in range(1, len(global_runs) - 1):
        prev_s = str(global_runs[r_idx - 1][0])
        mid_s = str(global_runs[r_idx][0])
        next_s = str(global_runs[r_idx + 1][0])
        m_start = int(global_runs[r_idx][1])  # type: ignore[arg-type]
        m_end = int(global_runs[r_idx][2])  # type: ignore[arg-type]
        m_count = m_end - m_start + 1
        m_dur = max(0.0, words[m_end].end - words[m_start].start)
        gap_before = words[m_start].start - words[m_start - 1].end
        gap_after = words[m_end + 1].start - words[m_end].end

        if (
            prev_s
            and prev_s == next_s
            and mid_s != prev_s
            and m_count <= 2
            and m_dur < 0.85
            and gap_before < 0.65
            and gap_after < 0.65
        ):
            for k in range(m_start, m_end + 1):
                out[k] = prev_s

    return out


def align_whisper_with_vtt_speakers(
    whisper_segments: List[TranscriptSegment],
    vtt_cues: List[VttCue],
) -> List[TranscriptSegment]:
    """
    Combine high-accuracy Whisper text with Zoom VTT speaker attribution & [Video Audio] tags.
    Uses exact word-level timestamps (TranscriptSegment.words) across the full lecture stream
    with overlap hysteresis and sentence-level boundary snapping so fast Q&A turns stay cleanly attributed.
    """
    if not whisper_segments:
        return []
    if not vtt_cues:
        return list(whisper_segments)

    turns = _build_speaker_turns(vtt_cues)
    if not turns:
        return list(whisper_segments)

    def lookup_speaker_for_interval(
        s_start: float,
        s_end: float,
        sticky_speaker: str = "",
        max_nearest_dist: float = 3.0,
    ) -> str:
        eff_start = s_start
        eff_end = s_end if s_end > s_start + 1e-4 else s_start + 0.08
        mid = 0.5 * (eff_start + eff_end)

        overlaps: List[Tuple[float, float, str]] = []
        for t in turns:
            if t.end < eff_start:
                continue
            if t.start > eff_end:
                break
            ov = min(eff_end, t.end) - max(eff_start, t.start)
            if ov > 0.0:
                t_mid = 0.5 * (t.start + t.end)
                overlaps.append((ov, abs(mid - t_mid), t.speaker))

        if overlaps:
            overlaps.sort(key=lambda item: (-item[0], item[1]))
            best_ov, _, best_spk = overlaps[0]
            # Hysteresis during simultaneous crosstalk: stay with sticky_speaker if it also overlaps
            # and the challenger does not exceed its overlap by at least 0.08s.
            if sticky_speaker and best_spk != sticky_speaker:
                for ov_s, _, spk_s in overlaps:
                    if spk_s == sticky_speaker and (best_ov - ov_s) < 0.08:
                        return sticky_speaker
            return best_spk

        nearest_spk = ""
        best_dist = max_nearest_dist
        for t in turns:
            if t.end <= eff_start:
                dist = eff_start - t.end
            elif t.start >= eff_end:
                dist = (t.start - eff_end) + 0.15
            else:
                dist = abs(mid - 0.5 * (t.start + t.end))
            if dist <= best_dist:
                best_dist = dist
                nearest_spk = t.speaker
        return nearest_spk

    has_word_ts = any(seg.words for seg in whisper_segments)
    atomic_pieces: List[Tuple[float, float, str, str]] = []

    if has_word_ts:
        all_words: List[WordTimestamp] = []
        for seg in whisper_segments:
            if seg.words:
                all_words.extend(seg.words)
            elif seg.text.strip():
                all_words.append(WordTimestamp(start=seg.start, end=seg.end, word=seg.text.strip()))

        if all_words:
            raw_speakers: List[str] = []
            prev_assigned = ""
            for w in all_words:
                spk = lookup_speaker_for_interval(
                    w.start,
                    w.end,
                    sticky_speaker=prev_assigned,
                    max_nearest_dist=2.5,
                )
                raw_speakers.append(spk)
                if spk:
                    prev_assigned = spk

            for idx in range(len(raw_speakers)):
                if not raw_speakers[idx]:
                    if idx > 0 and raw_speakers[idx - 1]:
                        raw_speakers[idx] = raw_speakers[idx - 1]
                    else:
                        for nxt in range(idx + 1, len(raw_speakers)):
                            if raw_speakers[nxt]:
                                raw_speakers[idx] = raw_speakers[nxt]
                                break

            smoothed = _snap_sentences_across_stream(all_words, raw_speakers)

            run_words: List[WordTimestamp] = [all_words[0]]
            run_spk = smoothed[0]
            for idx in range(1, len(all_words)):
                pause = all_words[idx].start - all_words[idx - 1].end
                if smoothed[idx] == run_spk and pause < 1.8:
                    run_words.append(all_words[idx])
                else:
                    piece_txt = _join_word_tokens(run_words)
                    if piece_txt:
                        atomic_pieces.append(
                            (run_words[0].start, run_words[-1].end, piece_txt, run_spk)
                        )
                    run_words = [all_words[idx]]
                    run_spk = smoothed[idx]

            piece_txt = _join_word_tokens(run_words)
            if piece_txt:
                atomic_pieces.append((run_words[0].start, run_words[-1].end, piece_txt, run_spk))
    else:
        prev_assigned = ""
        for seg in whisper_segments:
            txt = seg.text.strip()
            if not txt:
                continue
            spk = lookup_speaker_for_interval(
                seg.start,
                seg.end,
                sticky_speaker=prev_assigned,
                max_nearest_dist=3.5,
            )
            if spk:
                prev_assigned = spk
            atomic_pieces.append((seg.start, seg.end, txt, spk))

    aligned: List[TranscriptSegment] = []
    last_speaker = ""
    for s_start, s_end, txt, spk in atomic_pieces:
        if spk and spk != last_speaker:
            last_speaker = spk
            out_txt = f"{spk}: {txt}"
        else:
            out_txt = txt
        aligned.append(TranscriptSegment(start=s_start, end=s_end, text=out_txt))

    return aligned