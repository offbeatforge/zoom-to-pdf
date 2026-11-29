"""A4 PDF assembly with Unicode fonts, bold speaker tags, clickable Zoom & GitHub links, branding, and embedded keyframes."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from fpdf import FPDF

from . import version as app_version
from .config import HEBREW_CHAR_RE, SPEAKER_PREFIX_RE, format_ts, get_resource_root
from .models import Keyframe, TranscriptSegment


PRIVACY_DISCLAIMER = (
    "Privacy Notice: This document may contain images of individuals captured from the "
    "lecture recording. Do not publish or distribute this file without their consent."
)


def _has_speaker_prefix(text: str) -> bool:
    return bool(SPEAKER_PREFIX_RE.match(text.strip()))


def group_segments_into_paragraphs(
    segments: List[TranscriptSegment],
    max_chars: int = 480,
    pause_break_sec: float = 2.0,
) -> List[Tuple[float, str]]:
    paragraphs: List[Tuple[float, str]] = []
    buf_texts: List[str] = []
    buf_start: Optional[float] = None
    prev_end: float = 0.0
    buf_len = 0

    for seg in segments:
        txt = seg.text.strip()
        if not txt:
            continue

        should_flush = False
        if buf_texts:
            gap = seg.start - prev_end
            ends_sentence = buf_texts[-1].endswith((".", "?", "!"))
            starts_new_speaker = _has_speaker_prefix(txt)
            if starts_new_speaker:
                should_flush = True
            elif gap >= pause_break_sec:
                should_flush = True
            elif buf_len >= max_chars and ends_sentence:
                should_flush = True
            elif buf_len >= int(max_chars * 1.4):
                should_flush = True

        if should_flush and buf_start is not None:
            paragraphs.append((buf_start, " ".join(buf_texts)))
            buf_texts = []
            buf_start = None
            buf_len = 0

        if buf_start is None:
            buf_start = seg.start
        buf_texts.append(txt)
        buf_len += len(txt) + 1
        prev_end = seg.end

    if buf_texts and buf_start is not None:
        paragraphs.append((buf_start, " ".join(buf_texts)))

    return paragraphs


def _split_speaker_prefix(paragraph_text: str) -> Tuple[str, str]:
    """
    Split a paragraph into (speaker_label, body_text).
    Returns ("", paragraph_text) when no leading speaker prefix is present.
    """
    m = SPEAKER_PREFIX_RE.match(paragraph_text)
    if not m:
        return "", paragraph_text
    return m.group(1).strip(), m.group(2).strip()


def find_unicode_fonts() -> Tuple[Path, Path]:
    candidates = [
        (Path(r"C:\Windows\Fonts\arial.ttf"), Path(r"C:\Windows\Fonts\arialbd.ttf")),
        (Path(r"C:\Windows\Fonts\segoeui.ttf"), Path(r"C:\Windows\Fonts\segoeuib.ttf")),
        (Path(r"C:\Windows\Fonts\tahoma.ttf"), Path(r"C:\Windows\Fonts\tahomabd.ttf")),
        (Path(r"C:\Windows\Fonts\calibri.ttf"), Path(r"C:\Windows\Fonts\calibrib.ttf")),
        (
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ),
    ]
    for reg, bold in candidates:
        if reg.exists():
            return reg, bold if bold.exists() else reg
    raise FileNotFoundError("No Unicode TrueType font (Arial / Segoe UI / DejaVuSans) found.")


def _count_wrapped_lines(pdf: FPDF, text: str, max_w: float) -> int:
    """Estimate wrapped line count for the current font without altering cursor position."""
    if not text or max_w <= 1.0:
        return 1
    try:
        lines = pdf.multi_cell(max_w, 5.0, text, dry_run=True, output="LINES")
        if isinstance(lines, list) and lines:
            return len(lines)
    except TypeError:
        pass
    except Exception:
        pass

    eff_w = max(1.0, max_w - 2.0 * getattr(pdf, "c_margin", 1.0))
    total_lines = 0
    for raw_line in text.splitlines() or [""]:
        words = raw_line.split()
        if not words:
            total_lines += 1
            continue
        cur = words[0]
        total_lines += 1
        for w in words[1:]:
            cand = f"{cur} {w}"
            if pdf.get_string_width(cand) <= eff_w:
                cur = cand
            else:
                total_lines += 1
                cur = w
    return max(1, total_lines)


def _find_brand_icon() -> Optional[Path]:
    icon_path = get_resource_root() / "assets" / "app_icon_master.png"
    return icon_path if icon_path.is_file() else None


def _load_header_banner_image(banner_w_mm: float, banner_h_mm: float):
    """Crop the top wave-gradient strip from assets/background.png matching the banner aspect ratio."""
    bg_path = get_resource_root() / "assets" / "background.png"
    if not bg_path.is_file():
        return None
    try:
        from PIL import Image

        with Image.open(bg_path) as im:
            bg = im.convert("RGB")
            bg_w, bg_h = bg.size
            aspect = max(0.08, min(0.40, banner_h_mm / max(1.0, banner_w_mm)))
            crop_h = max(120, min(bg_h, int(round(bg_w * aspect))))
            return bg.crop((0, 0, bg_w, crop_h)).copy()
    except Exception:
        return None


class LecturePDF(FPDF):
    def __init__(
        self,
        doc_title: str,
        font_reg: Path,
        font_bold: Path,
        github_url: str = "",
    ) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.doc_title = doc_title
        self.github_url = github_url.strip()
        self.set_margins(14, 14, 14)
        self.set_auto_page_break(auto=True, margin=15)
        self.add_font("UniFont", "", str(font_reg))
        self.add_font("UniFont", "B", str(font_bold))
        if hasattr(self, "set_text_shaping"):
            try:
                self.set_text_shaping(use_shaping_engine=True, direction="ltr")
            except TypeError:
                try:
                    self.set_text_shaping(True)
                except Exception:
                    pass
            except Exception:
                pass
        self.alias_nb_pages()

    def footer(self) -> None:
        self.set_y(-11)
        usable_w = self.w - self.l_margin - self.r_margin
        self.set_draw_color(220, 226, 234)
        self.line(self.l_margin, self.get_y() - 0.8, self.l_margin + usable_w, self.get_y() - 0.8)

        left_w = 0.0
        if self.github_url:
            gh_display = self.github_url.removeprefix("https://").removeprefix("http://")
            self.set_x(self.l_margin)
            self.set_font("UniFont", "U", 7.5)
            self.set_text_color(42, 86, 153)
            left_w = self.get_string_width(gh_display) + 4.0
            self.cell(
                left_w,
                5,
                gh_display,
                align="L",
                link=self.github_url,
                new_x="RIGHT",
                new_y="TOP",
            )

        self.set_font("UniFont", "", 7.5)
        self.set_text_color(120, 128, 138)
        max_title_len = 46 if self.github_url else 68
        short_title = (
            self.doc_title
            if len(self.doc_title) <= max_title_len
            else self.doc_title[: max_title_len - 3] + "..."
        )
        right_w = max(40.0, usable_w - left_w)
        self.cell(right_w, 5, f"{short_title}   |   Page {self.page_no()} / {{nb}}", align="R")


def build_pdf(
    output_pdf: Path,
    source_label: str,
    keyframes: List[Keyframe],
    segments: List[TranscriptSegment],
    detected_lang: str,
    duration: float,
    transcript_engine_label: str,
    doc_title: Optional[str] = None,
    source_url: Optional[str] = None,
    lecture_date: Optional[str] = None,
) -> None:
    print(f"[4/4] Building PDF: {output_pdf.name}...", flush=True)
    font_reg, font_bold = find_unicode_fonts()
    title = (doc_title or "").strip() or Path(source_label).stem

    app_name = str(getattr(app_version, "APP_NAME", "Zoom to PDF") or "Zoom to PDF").strip()
    app_ver = str(getattr(app_version, "__version__", "") or "").strip()
    app_author = str(getattr(app_version, "APP_AUTHOR", "") or "").strip()
    github_url = str(getattr(app_version, "GITHUB_URL", "") or "").strip()

    pdf = LecturePDF(title, font_reg, font_bold, github_url=github_url)
    pdf.set_title(title)
    if app_author:
        pdf.set_author(app_author)
    pdf.set_creator(f"{app_name} v{app_ver}".strip() if app_ver else app_name)
    pdf.add_page()

    base_l_margin = pdf.l_margin
    usable_w = pdf.w - base_l_margin - pdf.r_margin
    image_frame_total = sum(1 for k in keyframes if k.image_path is not None)

    # --- Branded Header Banner (Emblem + Title + GitHub Link) ---
    icon_path = _find_brand_icon()
    banner_y = pdf.get_y()
    pad_x = 3.5
    pad_y = 3.0
    icon_size = 13.0
    icon_gap = 3.5

    text_x = base_l_margin + (pad_x + icon_size + icon_gap if icon_path else pad_x)
    text_w = usable_w - (text_x - base_l_margin) - pad_x

    title_line_h = 6.2
    sub_line_h = 4.5
    title_sub_gap = 1.2

    pdf.set_font("UniFont", "B", 13.5)
    title_lines = _count_wrapped_lines(pdf, title, text_w)
    text_block_h = title_lines * title_line_h + title_sub_gap + sub_line_h
    banner_h = max(icon_size + 2.0 * pad_y, text_block_h + 2.0 * pad_y)

    banner_img = _load_header_banner_image(usable_w, banner_h)
    banner_drawn = False
    if banner_img is not None:
        try:
            pdf.image(banner_img, x=base_l_margin, y=banner_y, w=usable_w, h=banner_h)
            banner_drawn = True
        except Exception:
            banner_drawn = False
    if not banner_drawn:
        pdf.set_fill_color(26, 74, 158)
        pdf.rect(base_l_margin, banner_y, usable_w, banner_h, style="F")

    if icon_path is not None:
        icon_y = banner_y + (banner_h - icon_size) / 2.0
        try:
            pdf.image(str(icon_path), x=base_l_margin + pad_x, y=icon_y, w=icon_size, h=icon_size)
        except Exception:
            pass

    content_y = banner_y + (banner_h - text_block_h) / 2.0
    pdf.set_xy(text_x, content_y)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("UniFont", "B", 13.5)
    pdf.multi_cell(text_w, title_line_h, title, new_x="LMARGIN", new_y="NEXT")

    sub_y = min(pdf.get_y() + title_sub_gap, banner_y + banner_h - pad_y - sub_line_h)
    pdf.set_xy(text_x, sub_y)
    brand_label = f"{app_name} v{app_ver}" if app_ver else app_name
    prefix_text = f"{brand_label}   |   " if github_url else brand_label
    pdf.set_font("UniFont", "", 8.0)
    pdf.set_text_color(227, 237, 255)
    pdf.cell(
        pdf.get_string_width(prefix_text),
        sub_line_h,
        prefix_text,
        new_x="RIGHT",
        new_y="TOP",
    )
    if github_url:
        gh_display = github_url.removeprefix("https://").removeprefix("http://")
        pdf.set_font("UniFont", "U", 8.0)
        pdf.set_text_color(255, 255, 255)
        pdf.cell(pdf.get_string_width(gh_display), sub_line_h, gh_display, link=github_url)

    pdf.set_xy(base_l_margin, banner_y + banner_h + 3.0)

    # --- Metadata Table ---
    clean_url = (source_url or "").strip()
    clean_lec_date = (lecture_date or "").strip()
    meta_rows: List[Tuple[str, str, Optional[str]]] = [
        ("Source file", source_label, None),
    ]
    if clean_url:
        display_url = clean_url if len(clean_url) <= 78 else clean_url[:75] + "..."
        meta_rows.append(("Zoom recording", display_url, clean_url))
    if clean_lec_date:
        meta_rows.append(("Lecture date", clean_lec_date, None))
    meta_rows.extend([
        ("Duration", format_ts(duration), None),
        ("Detected language", detected_lang.upper(), None),
        ("Transcript source", transcript_engine_label, None),
        ("Content keyframes", str(image_frame_total), None),
        ("Generated", datetime.now().strftime("%Y-%m-%d %H:%M"), None),
    ])

    col1_w = 40.0
    col2_w = usable_w - col1_w
    pdf.set_draw_color(210, 216, 224)
    for idx, (label, val, link_target) in enumerate(meta_rows):
        fill = idx % 2 == 0
        pdf.set_fill_color(245, 247, 250)
        pdf.set_text_color(45, 55, 72)
        pdf.set_font("UniFont", "B", 9)
        pdf.cell(col1_w, 6.2, f" {label}", border=1, fill=fill)
        if link_target:
            pdf.set_text_color(29, 78, 216)
            pdf.set_font("UniFont", "U", 9)
            pdf.cell(col2_w, 6.2, f" {val}", border=1, fill=fill, link=link_target, new_x="LMARGIN", new_y="NEXT")
            pdf.set_text_color(45, 55, 72)
        else:
            pdf.set_font("UniFont", "", 9)
            pdf.cell(col2_w, 6.2, f" {val}", border=1, fill=fill, new_x="LMARGIN", new_y="NEXT")

    # --- Privacy & Consent Disclaimer ---
    pdf.ln(2.5)
    pdf.set_fill_color(254, 249, 235)
    pdf.set_draw_color(226, 206, 154)
    pdf.set_text_color(92, 68, 22)
    pdf.set_font("UniFont", "", 8.2)
    pdf.multi_cell(
        usable_w,
        4.6,
        PRIVACY_DISCLAIMER,
        border=1,
        fill=True,
        new_x="LMARGIN",
        new_y="NEXT",
    )

    pdf.ln(4.5)

    ts_col_w = 18.0
    line_h = 5.2

    def render_paragraphs(segs: List[TranscriptSegment]) -> None:
        if not segs:
            return
        paragraphs = group_segments_into_paragraphs(segs)
        for ts, text in paragraphs:
            if pdf.get_y() + line_h > (pdf.h - pdf.b_margin):
                pdf.add_page()

            pdf.set_x(base_l_margin)
            pdf.set_font("UniFont", "B", 8.5)
            pdf.set_text_color(42, 86, 153)
            pdf.cell(ts_col_w, line_h, f"[{format_ts(ts)}]", new_x="RIGHT", new_y="TOP")

            speaker_label, body_text = _split_speaker_prefix(text)
            pdf.set_text_color(24, 28, 34)

            if speaker_label:
                is_rtl_speaker = bool(HEBREW_CHAR_RE.search(speaker_label))
                if is_rtl_speaker:
                    # Hebrew speaker label rendered via write() — no cell padding.
                    # Body follows on the same line; wrapped lines return to base_l_margin + ts_col_w
                    # — same column left edge as Latin speakers, no hanging indent under the name.
                    # Note: without BiDi shaping the label renders mirrored — separate task.
                    pdf.set_font("UniFont", "B", 9.5)
                    pdf.set_left_margin(base_l_margin + ts_col_w)
                    pdf.set_x(base_l_margin + ts_col_w)
                    try:
                        pdf.write(line_h, speaker_label)
                        pdf.write(line_h, ": " if body_text else ":")
                        if body_text:
                            pdf.set_font("UniFont", "", 9.5)
                            pdf.write(line_h, body_text)
                        pdf.ln(line_h)
                    finally:
                        pdf.set_left_margin(base_l_margin)
                        pdf.set_x(base_l_margin)
                else:
                    pdf.set_left_margin(base_l_margin + ts_col_w)
                    pdf.set_x(base_l_margin + ts_col_w)
                    try:
                        pdf.set_font("UniFont", "B", 9.5)
                        pdf.write(line_h, speaker_label)
                        pdf.write(line_h, ": " if body_text else ":")
                        if body_text:
                            pdf.set_font("UniFont", "", 9.5)
                            pdf.write(line_h, body_text)
                        pdf.ln(line_h)
                    finally:
                        pdf.set_left_margin(base_l_margin)
                        pdf.set_x(base_l_margin)
            else:
                pdf.set_font("UniFont", "", 9.5)
                pdf.multi_cell(usable_w - ts_col_w, line_h, body_text, new_x="LMARGIN", new_y="NEXT")

            pdf.ln(1.8)

    if not keyframes:
        render_paragraphs(segments)
        pdf.output(str(output_pdf))
        return

    intro_segs = [s for s in segments if s.start < keyframes[0].timestamp]
    if intro_segs:
        pdf.set_font("UniFont", "B", 10)
        pdf.set_text_color(28, 45, 72)
        pdf.cell(usable_w, 6.5, "Opening Speech", new_x="LMARGIN", new_y="NEXT")
        render_paragraphs(intro_segs)
        pdf.ln(2)

    frame_num = 0
    for i, kf in enumerate(keyframes):
        start_t = kf.timestamp
        end_t = keyframes[i + 1].timestamp if i + 1 < len(keyframes) else float("inf")
        block_segs = [s for s in segments if start_t <= s.start < end_t]

        if kf.image_path is None:
            if not block_segs:
                continue
            if pdf.get_y() + 18.0 > (pdf.h - pdf.b_margin):
                pdf.add_page()
            pdf.set_fill_color(244, 245, 247)
            pdf.set_text_color(72, 82, 96)
            pdf.set_font("UniFont", "B", 9.0)
            bar_title = kf.label or "Discussion / Camera Only"
            pdf.cell(
                usable_w,
                6.5,
                f"  {bar_title}   |   [{format_ts(kf.timestamp)}]",
                fill=True,
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(2.2)
            render_paragraphs(block_segs)
            pdf.ln(2.0)
            continue

        frame_num += 1
        aspect = kf.height / max(1, kf.width)
        img_w = usable_w
        img_h = img_w * aspect
        max_img_h = 115.0
        if img_h > max_img_h:
            img_h = max_img_h
            img_w = img_h / max(aspect, 1e-6)

        needed_h = 9.0 + img_h + 6.0
        if pdf.get_y() + needed_h > (pdf.h - pdf.b_margin):
            pdf.add_page()

        pdf.set_fill_color(236, 241, 248)
        pdf.set_text_color(28, 45, 72)
        pdf.set_font("UniFont", "B", 9.5)
        pdf.cell(
            usable_w,
            6.8,
            f"  Frame {frame_num:02d}   |   [{format_ts(kf.timestamp)}]",
            fill=True,
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.ln(1.5)

        img_x = base_l_margin + (usable_w - img_w) / 2.0
        img_y = pdf.get_y()
        pdf.image(str(kf.image_path), x=img_x, y=img_y, w=img_w, h=img_h)
        pdf.set_draw_color(195, 202, 212)
        pdf.rect(img_x, img_y, img_w, img_h)
        pdf.set_y(img_y + img_h + 3.5)

        render_paragraphs(block_segs)
        pdf.ln(2.5)

    pdf.output(str(output_pdf))
