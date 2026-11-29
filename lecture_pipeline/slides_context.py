"""Extract clean slide text, speaker notes, Whisper prompts, and high-res slide replacements from .pptx / .docx files."""

from __future__ import annotations

import os
import posixpath
import re
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .models import Keyframe

_COMMON_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "your", "you", "are", "was", "were",
    "have", "has", "had", "will", "would", "could", "should", "can", "may", "not", "but",
    "what", "when", "where", "which", "who", "how", "why", "all", "any", "each", "more",
    "most", "other", "some", "such", "only", "same", "than", "too", "very", "also", "into",
    "about", "over", "after", "before", "between", "through", "during", "without", "within",
    "slide", "lesson", "lecture", "class", "course", "week", "part", "section", "page",
    "introduction", "summary", "conclusion", "overview", "agenda", "questions", "discussion",
    "example", "examples", "note", "notes", "assignment", "homework", "reading", "readings",
    "today", "next", "first", "second", "third", "final", "click", "here", "please", "thank",
    "yes", "no", "true", "false", "one", "two", "three", "four", "five",
})


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _extract_paragraphs_from_xml(xml_bytes: bytes, para_tag: str = "p", text_tag: str = "t") -> List[str]:
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []

    lines: List[str] = []
    for elem in root.iter():
        if _local_name(elem.tag) == para_tag:
            chunks: List[str] = []
            for sub in elem.iter():
                if _local_name(sub.tag) == text_tag and sub.text:
                    chunks.append(sub.text)
            line = re.sub(r"\s+", " ", "".join(chunks)).strip()
            if line:
                lines.append(line)
    return lines


def _numeric_sort_key(member_name: str) -> Tuple[int, str]:
    m = re.search(r"(\d+)(?=\.xml$)", member_name)
    return (int(m.group(1)) if m else 999999, member_name)


def extract_pptx_text(pptx_path: Path) -> str:
    """Extract ordered slide text and speaker notes from a PowerPoint .pptx archive."""
    slide_blocks: List[str] = []
    all_lines: List[str] = []
    per_slide_lines: List[Tuple[str, List[str]]] = []

    with zipfile.ZipFile(pptx_path, "r") as zf:
        names = zf.namelist()
        slide_files = sorted(
            [n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)],
            key=_numeric_sort_key,
        )
        notes_files = sorted(
            [n for n in names if re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml", n)],
            key=_numeric_sort_key,
        )

        for idx, s_name in enumerate(slide_files, 1):
            lines = _extract_paragraphs_from_xml(zf.read(s_name), para_tag="p", text_tag="t")
            if lines:
                per_slide_lines.append((f"Slide {idx}", lines))
                all_lines.extend(lines)

        for idx, n_name in enumerate(notes_files, 1):
            lines = _extract_paragraphs_from_xml(zf.read(n_name), para_tag="p", text_tag="t")
            filtered = [ln for ln in lines if not ln.isdigit()]
            if filtered:
                per_slide_lines.append((f"Notes {idx}", filtered))

    slide_count = max(1, sum(1 for lbl, _ in per_slide_lines if lbl.startswith("Slide ")))
    line_counts = Counter(all_lines)
    repeated_boilerplate = {
        ln for ln, cnt in line_counts.items()
        if slide_count >= 4 and cnt >= max(3, int(slide_count * 0.4)) and len(ln) <= 90
    }

    for label, lines in per_slide_lines:
        clean_lines = [ln for ln in lines if ln not in repeated_boilerplate and not ln.isdigit()]
        if clean_lines:
            slide_blocks.append(f"[{label}]\n" + "\n".join(clean_lines))

    return "\n\n".join(slide_blocks).strip()


def extract_docx_text(docx_path: Path) -> str:
    """Extract paragraph text from a Word .docx archive."""
    with zipfile.ZipFile(docx_path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            return ""
        lines = _extract_paragraphs_from_xml(zf.read("word/document.xml"), para_tag="p", text_tag="t")
    return "\n".join(lines).strip()


def extract_presentation_context(file_path: Path, max_chars: int = 24000) -> str:
    """
    Extract clean reference text from a .pptx, .docx, .txt, or .md course file.
    Returns empty string on unsupported/unreadable files rather than raising.
    """
    if not file_path.exists() or not file_path.is_file():
        return ""

    ext = file_path.suffix.lower()
    raw_text = ""
    try:
        if ext == ".pptx":
            raw_text = extract_pptx_text(file_path)
        elif ext == ".docx":
            raw_text = extract_docx_text(file_path)
        elif ext in (".txt", ".md"):
            raw_text = file_path.read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        return ""

    if not raw_text:
        return ""

    cleaned = re.sub(r"\n{3,}", "\n\n", raw_text).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit("\n", 1)[0].strip()
    return cleaned


def extract_key_terms_from_text(context_text: str, max_terms: int = 45) -> List[str]:
    """
    Extract high-signal proper nouns, multi-word capitalized terms, acronyms,
    and domain names (e.g. 'app.cesura.ai' -> 'Cesura') for Whisper initial_prompt.
    """
    if not context_text:
        return []

    candidates: List[str] = []

    for m in re.finditer(r"\b(?:https?://)?(?:www\.|app\.)?([a-zA-Z][a-zA-Z0-9\-]{2,24})\.(?:ai|io|edu|org|com|gov|ac\.il)\b", context_text):
        brand = m.group(1).strip("-")
        if brand.lower() not in _COMMON_STOPWORDS and len(brand) >= 3:
            candidates.append(brand.capitalize())

    for m in re.finditer(r"\b([A-Z][a-zA-Z'\-]{1,24}(?:[ \t]+[A-Z][a-zA-Z'\-]{1,24}){1,3})\b", context_text):
        phrase = m.group(1).strip()
        words = [w.strip("'-").lower() for w in phrase.split()]
        if all(w in _COMMON_STOPWORDS for w in words):
            continue
        candidates.append(phrase)

    for m in re.finditer(r"\b([A-Z]{2,8}|[A-Z][a-z]+[A-Z][a-zA-Z]*)\b", context_text):
        tok = m.group(1)
        if tok.lower() not in _COMMON_STOPWORDS:
            candidates.append(tok)

    for m in re.finditer(r"(?<=[a-z,;:][ \t])([A-Z][a-z]{2,24})\b", context_text):
        word = m.group(1)
        if word.lower() not in _COMMON_STOPWORDS:
            candidates.append(word)

    seen_lower = set()
    covered_words = set()
    unique: List[str] = []
    for cand in candidates:
        low = cand.lower()
        if low in seen_lower or low in _COMMON_STOPWORDS:
            continue
        if " " not in low and low in covered_words:
            continue
        seen_lower.add(low)
        for part in low.split():
            covered_words.add(part)
        unique.append(cand)
        if len(unique) >= max_terms:
            break

    return unique


def build_whisper_initial_prompt(
    context_text: str = "",
    lecture_title: str = "",
    speaker_names: Optional[Iterable[str]] = None,
    max_chars: int = 620,
) -> str:
    """
    Build a concise, clean Whisper initial_prompt (under ~200 tokens) containing the lecture title,
    key terminology/proper nouns from slides, and Zoom participant names.
    """
    parts: List[str] = []
    clean_title = " ".join((lecture_title or "").split()).strip()
    if clean_title:
        parts.append(f"Lecture: {clean_title}.")

    terms: List[str] = []
    seen = set()

    for term in extract_key_terms_from_text(context_text, max_terms=40):
        low = term.lower()
        if low not in seen:
            seen.add(low)
            terms.append(term)

    if speaker_names:
        for spk in speaker_names:
            clean_spk = " ".join(str(spk).split()).strip()
            if not clean_spk or clean_spk.startswith("["):
                continue
            low = clean_spk.lower()
            if low not in seen:
                seen.add(low)
                terms.append(clean_spk)

    if terms:
        parts.append("Key terms and names: " + ", ".join(terms) + ".")

    prompt = " ".join(parts).strip()
    if len(prompt) > max_chars:
        prompt = prompt[:max_chars].rsplit(",", 1)[0].strip() + "."
    return prompt


def find_sidecar_slides_file(video_path: Path) -> Optional[Path]:
    """
    Auto-detect a companion .pptx presentation in the same folder as a local lecture video.
    Prefers an exact stem match; otherwise returns the sole .pptx file in the folder if unambiguous.
    """
    if not video_path or not video_path.parent.exists():
        return None
    exact = video_path.with_suffix(".pptx")
    if exact.exists():
        return exact
    pptx_files = sorted(
        [p for p in video_path.parent.glob("*.pptx") if not p.name.startswith("~$")]
    )
    if len(pptx_files) == 1:
        return pptx_files[0]
    return None


def get_pptx_video_slide_numbers(pptx_path: Path) -> Set[int]:
    """
    Return 1-based slide numbers that contain embedded or linked video players
    (p:videoFile / media relationships) so live video keyframes are never overwritten
    with a static black-box placeholder from the .pptx deck.
    """
    video_slides: Set[int] = set()
    if not pptx_path or not pptx_path.exists() or pptx_path.suffix.lower() != ".pptx":
        return video_slides

    try:
        with zipfile.ZipFile(pptx_path, "r") as zf:
            names = set(zf.namelist())
            slide_files = sorted(
                [n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)],
                key=_numeric_sort_key,
            )
            for idx, s_name in enumerate(slide_files, 1):
                xml_bytes = zf.read(s_name)
                if b"videoFile" in xml_bytes or b"media" in xml_bytes:
                    video_slides.add(idx)
                    continue
                rels = _read_rels_map(zf, names, s_name)
                for _, (target, rtype) in rels.items():
                    low_t = target.lower()
                    low_r = rtype.lower()
                    if (
                        "video" in low_r
                        or "media" in low_r
                        or low_t.endswith((".mp4", ".wmv", ".avi", ".mov", ".m4v", ".webm"))
                    ):
                        video_slides.add(idx)
                        break
    except Exception:
        pass
    return video_slides


def _slide_number_sort_key(path: Path) -> Tuple[int, str]:
    m = re.search(r"(\d+)", path.stem)
    return (int(m.group(1)) if m else 999999, path.name)


def _render_pptx_via_powerpoint_com(pptx_copy: Path, out_dir: Path) -> List[Path]:
    """Render .pptx slides to PNGs on Windows using installed Microsoft PowerPoint COM automation."""
    if sys.platform != "win32":
        return []

    ps_script = r"""
$ErrorActionPreference = 'Stop'
$inPath = $env:LT_PPTX_IN
$outDir = $env:LT_PPTX_OUT
$ppt = $null
$pres = $null
try {
    $ppt = New-Object -ComObject PowerPoint.Application
    $pres = $ppt.Presentations.Open($inPath, $true, $false, $false)
    # 18 = ppSaveAsPNG
    $pres.SaveAs($outDir, 18)
} finally {
    if ($pres -ne $null) {
        try { $pres.Close() } catch {}
    }
    if ($ppt -ne $null) {
        try { $ppt.Quit() } catch {}
    }
}
"""
    env = os.environ.copy()
    env["LT_PPTX_IN"] = str(pptx_copy.resolve())
    env["LT_PPTX_OUT"] = str(out_dir.resolve())
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
            creationflags=creationflags,
        )
        if res.returncode != 0:
            return []
    except Exception:
        return []

    pngs = sorted(out_dir.glob("*.png"), key=_slide_number_sort_key)
    if not pngs:
        pngs = sorted(out_dir.glob("*.PNG"), key=_slide_number_sort_key)
    return pngs


def _render_pptx_via_libreoffice(pptx_copy: Path, out_dir: Path) -> List[Path]:
    """Fallback renderer using LibreOffice + pdftoppm if MS PowerPoint is unavailable."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        for cand in (
            Path(r"C:\Program Files\LibreOffice\program\soffice.exe"),
            Path(r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"),
        ):
            if cand.exists():
                soffice = str(cand)
                break
    if not soffice:
        return []
    try:
        import pymupdf  # noqa
    except Exception:
        try:
            import fitz as pymupdf  # noqa
        except Exception:
            return []

    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        res_pdf = subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(out_dir), str(pptx_copy)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            creationflags=creationflags,
        )
        pdf_file = out_dir / f"{pptx_copy.stem}.pdf"
        if res_pdf.returncode != 0 or not pdf_file.exists():
            return []

        try:
            import pymupdf as _fitz
        except Exception:
            import fitz as _fitz
        doc = _fitz.open(str(pdf_file))
        try:
            for page_idx, page in enumerate(doc, 1):
                mat = _fitz.Matrix(150 / 72.0, 150 / 72.0)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                pix.save(str(out_dir / f"slide-{page_idx}.png"))
        finally:
            doc.close()
    except Exception:
        return []

    return sorted(out_dir.glob("slide-*.png"), key=_slide_number_sort_key)


def _load_pil_fonts() -> Tuple[Path, Path]:
    candidates = [
        (Path(r"C:\Windows\Fonts\segoeui.ttf"), Path(r"C:\Windows\Fonts\segoeuib.ttf")),
        (Path(r"C:\Windows\Fonts\arial.ttf"), Path(r"C:\Windows\Fonts\arialbd.ttf")),
        (Path(r"C:\Windows\Fonts\calibri.ttf"), Path(r"C:\Windows\Fonts\calibrib.ttf")),
        (
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ),
    ]
    for reg, bold in candidates:
        if reg.exists():
            return reg, bold if bold.exists() else reg
    raise FileNotFoundError("No TrueType font available")


def _parse_hex_rgb(hex_str: str, default: Tuple[int, int, int] = (28, 34, 42)) -> Tuple[int, int, int]:
    cleaned = (hex_str or "").strip().lstrip("#")
    if len(cleaned) == 6:
        try:
            return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
        except ValueError:
            pass
    return default


def _resolve_zip_rel_target(base_xml_member: str, target: str) -> str:
    base_dir = posixpath.dirname(base_xml_member)
    joined = posixpath.normpath(posixpath.join(base_dir, target))
    return joined.lstrip("/")


def _read_rels_map(zf: zipfile.ZipFile, names: set, xml_member: str) -> Dict[str, Tuple[str, str]]:
    """Return {rId: (resolved_zip_path, relationship_type)} for a given OpenXML part."""
    rels_member = f"{posixpath.dirname(xml_member)}/_rels/{posixpath.basename(xml_member)}.rels"
    out: Dict[str, Tuple[str, str]] = {}
    if rels_member not in names:
        return out
    try:
        r_root = ET.fromstring(zf.read(rels_member))
        for rel in r_root.iter():
            if _local_name(rel.tag) == "Relationship":
                rid = rel.attrib.get("Id", "")
                target = rel.attrib.get("Target", "")
                rtype = rel.attrib.get("Type", "")
                if rid and target:
                    out[rid] = (_resolve_zip_rel_target(xml_member, target), rtype)
    except Exception:
        pass
    return out


def _parse_xfrm_emu(elem: ET.Element) -> Optional[Tuple[int, int, int, int]]:
    """Extract (x, y, cx, cy) in EMUs from an element's xfrm subtree."""
    xfrm = None
    for sub in elem.iter():
        if _local_name(sub.tag) == "xfrm":
            xfrm = sub
            break
    if xfrm is None:
        return None
    off = None
    ext = None
    for child in xfrm:
        ln = _local_name(child.tag)
        if ln == "off":
            off = child
        elif ln == "ext":
            ext = child
    if off is None or ext is None:
        return None
    try:
        x = int(off.attrib.get("x", "0"))
        y = int(off.attrib.get("y", "0"))
        cx = int(ext.attrib.get("cx", "0"))
        cy = int(ext.attrib.get("cy", "0"))
        if cx > 0 and cy > 0:
            return x, y, cx, cy
    except ValueError:
        pass
    return None


def _extract_placeholder_boxes(root: ET.Element) -> Dict[Tuple[str, str], Tuple[int, int, int, int]]:
    """Map (ph_type, ph_idx) -> (x, y, cx, cy) from a slideLayout or slideMaster XML."""
    boxes: Dict[Tuple[str, str], Tuple[int, int, int, int]] = {}
    for el in root.iter():
        if _local_name(el.tag) != "sp":
            continue
        box = _parse_xfrm_emu(el)
        if not box:
            continue
        ph_type = ""
        ph_idx = ""
        for sub in el.iter():
            if _local_name(sub.tag) == "ph":
                ph_type = sub.attrib.get("type", "")
                ph_idx = sub.attrib.get("idx", "")
                break
        if ph_type or ph_idx:
            boxes[(ph_type, ph_idx)] = box
            if (ph_type, "") not in boxes:
                boxes[(ph_type, "")] = box
    return boxes


def _extract_bg_from_xml(
    zf: zipfile.ZipFile,
    names: set,
    xml_member: str,
    root: ET.Element,
) -> Tuple[Optional[Tuple[int, int, int]], Optional[bytes]]:
    """Extract solid RGB color or background picture bytes from a slide / layout / master XML."""
    rels = _read_rels_map(zf, names, xml_member)
    for el in root.iter():
        if _local_name(el.tag) == "bg":
            for sub in el.iter():
                if _local_name(sub.tag) == "blip":
                    for k, v in sub.attrib.items():
                        if k.endswith("}embed") or k == "embed":
                            target_path = rels.get(v, ("", ""))[0]
                            if target_path in names:
                                return None, zf.read(target_path)
            for sub in el.iter():
                if _local_name(sub.tag) == "srgbClr" and "val" in sub.attrib:
                    return _parse_hex_rgb(sub.attrib["val"], (255, 255, 255)), None
            break
    return None, None


def _render_pptx_pure_python(pptx_copy: Path, out_dir: Path) -> List[Path]:
    """
    Pure-Python .pptx slide renderer using Pillow + OpenXML geometry, slideLayout/slideMaster inheritance,
    and embedded images. Renders crisp 1600px slides even when MS PowerPoint and LibreOffice are absent.
    """
    try:
        font_reg_path, font_bold_path = _load_pil_fonts()
    except Exception:
        return []

    font_cache: Dict[Tuple[bool, int], ImageFont.FreeTypeFont] = {}

    def get_font(is_bold: bool, px_size: int) -> ImageFont.FreeTypeFont:
        sz = max(11, min(96, px_size))
        key = (is_bold, sz)
        if key not in font_cache:
            fpath = font_bold_path if is_bold else font_reg_path
            font_cache[key] = ImageFont.truetype(str(fpath), sz)
        return font_cache[key]

    rendered_paths: List[Path] = []
    with zipfile.ZipFile(pptx_copy, "r") as zf:
        names = set(zf.namelist())
        slide_w_emu = 12192000
        slide_h_emu = 6858000
        if "ppt/presentation.xml" in names:
            try:
                pres_root = ET.fromstring(zf.read("ppt/presentation.xml"))
                for el in pres_root.iter():
                    if _local_name(el.tag) == "sldSz":
                        slide_w_emu = max(1000000, int(el.attrib.get("cx", str(slide_w_emu))))
                        slide_h_emu = max(1000000, int(el.attrib.get("cy", str(slide_h_emu))))
                        break
            except Exception:
                pass

        canvas_w = 1600
        canvas_h = max(600, int(round(canvas_w * (slide_h_emu / float(slide_w_emu)))))
        scale_x = canvas_w / float(slide_w_emu)
        scale_y = canvas_h / float(slide_h_emu)

        layout_cache: Dict[str, Tuple[Dict[Tuple[str, str], Tuple[int, int, int, int]], Optional[Tuple[int, int, int]], Optional[bytes]]] = {}

        def get_layout_info(layout_member: str):
            if layout_member in layout_cache:
                return layout_cache[layout_member]
            boxes: Dict[Tuple[str, str], Tuple[int, int, int, int]] = {}
            bg_col: Optional[Tuple[int, int, int]] = None
            bg_img: Optional[bytes] = None
            if layout_member in names:
                try:
                    l_root = ET.fromstring(zf.read(layout_member))
                    l_rels = _read_rels_map(zf, names, layout_member)
                    for _, (t_path, rtype) in l_rels.items():
                        if rtype.endswith("/slideMaster") and t_path in names:
                            m_root = ET.fromstring(zf.read(t_path))
                            boxes.update(_extract_placeholder_boxes(m_root))
                            m_col, m_img = _extract_bg_from_xml(zf, names, t_path, m_root)
                            if m_col is not None or m_img is not None:
                                bg_col, bg_img = m_col, m_img
                            break
                    boxes.update(_extract_placeholder_boxes(l_root))
                    l_col, l_img = _extract_bg_from_xml(zf, names, layout_member, l_root)
                    if l_col is not None or l_img is not None:
                        bg_col, bg_img = l_col, l_img
                except Exception:
                    pass
            layout_cache[layout_member] = (boxes, bg_col, bg_img)
            return layout_cache[layout_member]

        slide_files = sorted(
            [n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)],
            key=_numeric_sort_key,
        )

        for idx, s_name in enumerate(slide_files, 1):
            try:
                s_root = ET.fromstring(zf.read(s_name))
            except Exception:
                continue

            rels_full = _read_rels_map(zf, names, s_name)
            rels_map: Dict[str, str] = {rid: target for rid, (target, _) in rels_full.items()}
            layout_member = ""
            for _, (target, rtype) in rels_full.items():
                if rtype.endswith("/slideLayout"):
                    layout_member = target
                    break

            inherited_boxes, inherited_bg_col, inherited_bg_img = get_layout_info(layout_member)
            s_bg_col, s_bg_img = _extract_bg_from_xml(zf, names, s_name, s_root)
            bg_img_bytes = s_bg_img if s_bg_img is not None else inherited_bg_img
            bg_color = s_bg_col if s_bg_col is not None else (inherited_bg_col or (255, 255, 255))

            img = Image.new("RGB", (canvas_w, canvas_h), bg_color)
            if bg_img_bytes is not None:
                try:
                    with Image.open(BytesIO(bg_img_bytes)) as bg_im:
                        bg_rgb = bg_im.convert("RGB").resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)
                        img.paste(bg_rgb, (0, 0))
                except Exception:
                    pass

            draw = ImageDraw.Draw(img)
            bg_lum = 0.299 * bg_color[0] + 0.587 * bg_color[1] + 0.114 * bg_color[2]
            default_fg = (245, 247, 250) if bg_lum < 110 else (26, 32, 44)

            sp_tree = None
            for el in s_root.iter():
                if _local_name(el.tag) == "spTree":
                    sp_tree = el
                    break
            if sp_tree is None:
                continue

            for child in sp_tree:
                tag_local = _local_name(child.tag)

                if tag_local == "pic":
                    box = _parse_xfrm_emu(child)
                    embed_id = ""
                    for sub in child.iter():
                        if _local_name(sub.tag) == "blip":
                            for k, v in sub.attrib.items():
                                if k.endswith("}embed") or k == "embed":
                                    embed_id = v
                                    break
                    if box and embed_id and embed_id in rels_map:
                        media_member = rels_map[embed_id]
                        if media_member in names:
                            try:
                                raw_bytes = zf.read(media_member)
                                with Image.open(BytesIO(raw_bytes)) as pic_im:
                                    pic_rgba = pic_im.convert("RGBA")
                                    px = max(0, int(round(box[0] * scale_x)))
                                    py = max(0, int(round(box[1] * scale_y)))
                                    pw = max(4, min(canvas_w - px, int(round(box[2] * scale_x))))
                                    ph = max(4, min(canvas_h - py, int(round(box[3] * scale_y))))
                                    pic_resized = pic_rgba.resize((pw, ph), Image.Resampling.LANCZOS)
                                    img.paste(pic_resized, (px, py), pic_resized)
                            except Exception:
                                pass
                    continue

                if tag_local == "sp":
                    ph_type = ""
                    ph_idx = ""
                    for sub in child.iter():
                        if _local_name(sub.tag) == "ph":
                            ph_type = sub.attrib.get("type", "")
                            ph_idx = sub.attrib.get("idx", "")
                            break

                    box = _parse_xfrm_emu(child)
                    if not box and (ph_type or ph_idx):
                        box = inherited_boxes.get((ph_type, ph_idx)) or inherited_boxes.get((ph_type, ""))

                    if not box:
                        px, py, pw, ph = int(canvas_w * 0.07), int(canvas_h * 0.08), int(canvas_w * 0.86), int(canvas_h * 0.84)
                    else:
                        px = max(0, int(round(box[0] * scale_x)))
                        py = max(0, int(round(box[1] * scale_y)))
                        pw = max(20, min(canvas_w - px, int(round(box[2] * scale_x))))
                        ph = max(16, min(canvas_h - py, int(round(box[3] * scale_y))))

                    is_title_box = ph_type in ("title", "ctrTitle", "subTitle")

                    shape_fill: Optional[Tuple[int, int, int]] = None
                    for sub in child.iter():
                        if _local_name(sub.tag) == "spPr":
                            for s2 in sub:
                                if _local_name(s2.tag) == "solidFill":
                                    for c_el in s2.iter():
                                        if _local_name(c_el.tag) == "srgbClr" and "val" in c_el.attrib:
                                            shape_fill = _parse_hex_rgb(c_el.attrib["val"], bg_color)
                                            break
                            break
                    if shape_fill is not None and shape_fill != bg_color:
                        draw.rectangle([px, py, px + pw, py + ph], fill=shape_fill)

                    box_bg = shape_fill if shape_fill is not None else bg_color
                    box_lum = 0.299 * box_bg[0] + 0.587 * box_bg[1] + 0.114 * box_bg[2]
                    box_fg = (245, 247, 250) if box_lum < 110 else default_fg

                    cur_y = py + 8
                    pad_x = 12
                    avail_w = max(40, pw - 2 * pad_x)

                    for p_el in child.iter():
                        if _local_name(p_el.tag) != "p":
                            continue
                        runs: List[Tuple[str, bool, int, Tuple[int, int, int]]] = []
                        has_bullet = False
                        for sub in p_el.iter():
                            ln = _local_name(sub.tag)
                            if ln in ("buChar", "buAutoNum"):
                                has_bullet = True

                        for r_el in p_el:
                            if _local_name(r_el.tag) != "r":
                                continue
                            t_str = ""
                            r_bold = is_title_box
                            r_sz_pt = 32 if ph_type in ("title", "ctrTitle") else (22 if ph_type == "subTitle" else 19)
                            r_color = box_fg
                            for sub in r_el:
                                sln = _local_name(sub.tag)
                                if sln == "t" and sub.text:
                                    t_str += sub.text
                                elif sln == "rPr":
                                    if "b" in sub.attrib:
                                        r_bold = sub.attrib["b"] in ("1", "true", "True")
                                    if "sz" in sub.attrib:
                                        try:
                                            r_sz_pt = max(10, int(sub.attrib["sz"]) // 100)
                                        except ValueError:
                                            pass
                                    for c_el in sub.iter():
                                        if _local_name(c_el.tag) == "srgbClr" and "val" in c_el.attrib:
                                            r_color = _parse_hex_rgb(c_el.attrib["val"], box_fg)
                                            break
                            if t_str:
                                runs.append((t_str, r_bold, r_sz_pt, r_color))

                        full_p_text = "".join(r[0] for r in runs).strip()
                        if not full_p_text or full_p_text.isdigit():
                            continue

                        if has_bullet and not is_title_box:
                            full_p_text = "• " + full_p_text

                        _, p_bold, p_pt, p_col = runs[0]
                        px_font_sz = int(round(p_pt * (canvas_w / 960.0)))
                        pil_font = get_font(p_bold, px_font_sz)
                        line_step = int(round(px_font_sz * 1.28))

                        words = full_p_text.split(" ")
                        cur_line = ""
                        for w_tok in words:
                            test_line = f"{cur_line} {w_tok}".strip() if cur_line else w_tok
                            bbox = draw.textbbox((0, 0), test_line, font=pil_font)
                            if (bbox[2] - bbox[0]) <= avail_w or not cur_line:
                                cur_line = test_line
                            else:
                                if cur_y + line_step <= py + ph:
                                    draw.text((px + pad_x, cur_y), cur_line, fill=p_col, font=pil_font)
                                cur_y += line_step
                                cur_line = w_tok
                        if cur_line and cur_y + line_step <= py + ph + 8:
                            draw.text((px + pad_x, cur_y), cur_line, fill=p_col, font=pil_font)
                            cur_y += int(round(line_step * 1.15))

            out_png = out_dir / f"Slide{idx}.png"
            img.save(out_png, format="PNG")
            rendered_paths.append(out_png)

    return rendered_paths


def render_pptx_slides_to_images(pptx_path: Path, work_dir: Path) -> Tuple[List[Tuple[int, Path]], bool]:
    """
    Render every slide of a .pptx deck into a clean high-resolution image.
    Returns ([(1-based slide_number, image_path), ...], is_native_renderer).
    """
    if not pptx_path or not pptx_path.exists() or pptx_path.suffix.lower() != ".pptx":
        return [], False

    render_root = work_dir / "pptx_rendered"
    render_root.mkdir(parents=True, exist_ok=True)
    ascii_pptx = render_root / "deck_input.pptx"
    shutil.copy2(pptx_path, ascii_pptx)

    slides_out_dir = render_root / "slides_export"
    if slides_out_dir.exists():
        shutil.rmtree(slides_out_dir, ignore_errors=True)
    slides_out_dir.mkdir(parents=True, exist_ok=True)

    is_native = True
    rendered = _render_pptx_via_powerpoint_com(ascii_pptx, slides_out_dir)
    if not rendered:
        rendered = _render_pptx_via_libreoffice(ascii_pptx, slides_out_dir)
    if not rendered:
        is_native = False
        rendered = _render_pptx_pure_python(ascii_pptx, slides_out_dir)

    result: List[Tuple[int, Path]] = []
    for idx, img_p in enumerate(rendered, 1):
        m = re.search(r"(\d+)", img_p.stem)
        slide_num = int(m.group(1)) if m else idx
        result.append((slide_num, img_p))
    return result, is_native


def _prepare_gray_and_edges(bgr: np.ndarray, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    resized = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    grad_u8 = np.clip(grad * 0.5, 0, 255).astype(np.uint8)
    return blur, grad_u8


def _has_large_black_box(bgr: np.ndarray) -> bool:
    """
    Detect a *pure static black placeholder* (video player waiting to start, or .pptx 'black box'
    shape). A dark scene *inside* a playing video must NOT be treated as a placeholder, otherwise
    a real live frame would be overwritten by the .pptx black rectangle. Distinguish by internal
    variance: placeholder = near-zero std; video scene = structure/edges present.
    """
    small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    core = gray[20:160, 20:300]
    dark_ratio = float(np.mean(core < 15))
    if dark_ratio < 0.28:
        return False
    dark_mask = (core < 15).astype(np.uint8)
    num, _, stats, _ = cv2.connectedComponentsWithStats(dark_mask)
    if num <= 1:
        return False
    best_i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[best_i]
    if area / float(core.size) < 0.28:
        return False
    if w < 20 or h < 20:
        return False
    region = core[y:y + h, x:x + w]
    # Pure black placeholder box → variance ≈ 0. A dark video scene → many edges/pixels.
    return float(np.std(region)) < 12.0


def _mask_top_right_pip(img, frac: float = 0.22):
    """Mask top-right corner (Zoom PiP) with neutral fill before NCC."""
    out = img.copy()
    h, w = out.shape[:2]
    y1 = max(2, int(h * frac))
    x0 = max(2, w - int(w * frac))
    if out.size:
        valid = float(np.mean(np.concatenate([out[:y1, :x0].ravel(), out[y1:, :].ravel()])))
    else:
        valid = 0.0
    out[:y1, x0:] = valid
    return out


def _score_frame_against_slide(
    frame_gray: np.ndarray,
    frame_grad: np.ndarray,
    slide_bgr: np.ndarray,
    is_native_render: bool = True,
) -> float:
    """
    Compute multi-scale normalized cross-correlation combining intensity and gradient structure.
    Handles fullscreen slide sharing (scale ~1.0) and PowerPoint Edit/Presenter window sharing (scales ~0.68..0.85),
    while staying robust against a small Zoom PiP webcam overlay in one corner.
    """
    frame_gray = _mask_top_right_pip(frame_gray, 0.22)
    frame_grad = _mask_top_right_pip(frame_grad, 0.22)
    fh, fw = frame_gray.shape[:2]
    sh, sw = slide_bgr.shape[:2]
    slide_aspect = sw / float(max(1, sh))

    best_score = -1.0
    best_title_score = -1.0
    for scale in (1.0, 0.84, 0.74):
        th = int(round(fh * scale))
        tw = int(round(th * slide_aspect))
        if tw > fw:
            tw = fw
            th = int(round(tw / max(0.2, slide_aspect)))
        if th < 80 or tw < 120:
            continue

        s_gray, s_grad = _prepare_gray_and_edges(slide_bgr, tw, th)
        s_gray = _mask_top_right_pip(s_gray, 0.22)
        s_grad = _mask_top_right_pip(s_grad, 0.22)
        if float(np.std(s_gray)) < 4.0:
            continue

        my = max(2, int(th * 0.06))
        mx = max(2, int(tw * 0.08))
        tpl_g = s_gray[my:th - my, mx:tw - mx]
        tpl_e = s_grad[my:th - my, mx:tw - mx]

        if tpl_g.shape[0] >= frame_gray.shape[0] or tpl_g.shape[1] >= frame_gray.shape[1]:
            fy0 = (fh - tpl_g.shape[0]) // 2
            fx0 = (fw - tpl_g.shape[1]) // 2
            roi_g = frame_gray[fy0:fy0 + tpl_g.shape[0], fx0:fx0 + tpl_g.shape[1]]
            roi_e = frame_grad[fy0:fy0 + tpl_e.shape[0], fx0:fx0 + tpl_e.shape[1]]
            res_g = cv2.matchTemplate(roi_g, tpl_g, cv2.TM_CCOEFF_NORMED)
            res_e = cv2.matchTemplate(roi_e, tpl_e, cv2.TM_CCOEFF_NORMED)
        else:
            res_g = cv2.matchTemplate(frame_gray, tpl_g, cv2.TM_CCOEFF_NORMED)
            res_e = cv2.matchTemplate(frame_grad, tpl_e, cv2.TM_CCOEFF_NORMED)

        score_g = float(np.max(res_g))
        score_e = float(np.max(res_e))
        if is_native_render:
            combined = 0.50 * score_g + 0.50 * score_e
        else:
            combined = 0.25 * score_g + 0.75 * score_e

        # Title-band channel (upper 22% of slide)
        title_h = max(12, int(th * 0.22))
        tpl_t_g = s_gray[my:my + title_h, mx:tw - mx]
        tpl_t_e = s_grad[my:my + title_h, mx:tw - mx]
        title_combined = -1.0
        if tpl_t_g.shape[0] < frame_gray.shape[0] and tpl_t_g.shape[1] < frame_gray.shape[1]:
            try:
                res_tg = cv2.matchTemplate(frame_gray, tpl_t_g, cv2.TM_CCOEFF_NORMED)
                res_te = cv2.matchTemplate(frame_grad, tpl_t_e, cv2.TM_CCOEFF_NORMED)
                tscore_g = float(np.max(res_tg))
                tscore_e = float(np.max(res_te))
                if is_native_render:
                    title_combined = 0.50 * tscore_g + 0.50 * tscore_e
                else:
                    title_combined = 0.25 * tscore_g + 0.75 * tscore_e
            except cv2.error:
                title_combined = -1.0

        if combined > best_score:
            best_score = combined
            best_title_score = title_combined

    if best_title_score >= 0.30:
        return 0.55 * best_score + 0.45 * best_title_score
    return best_score


def _save_clean_slide_jpeg(
    slide_img_path: Path,
    out_path: Path,
    max_width: int = 1600,
    quality: int = 88,
) -> Tuple[int, int]:
    with Image.open(slide_img_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if w > max_width:
            new_h = int(round(h * (max_width / w)))
            rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
            w, h = rgb.size
        rgb.save(out_path, format="JPEG", quality=quality, optimize=True)
    return w, h


def _crop_zoom_chrome(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Remove the top Zoom 'You are screen sharing' toolbar strip and the bottom video-player strip
    before matching against .pptx slides. Without this, a real slide shown underneath the toolbar
    loses ~10% of its content to the black bar and the correlation score drops below threshold —
    causing the same slide to be captured twice (with and without toolbar).
    """
    h = frame_bgr.shape[0]
    top_cut = int(round(h * 0.10))
    bot_cut = int(round(h * 0.06))
    if h <= top_cut + bot_cut + 40:
        return frame_bgr
    return frame_bgr[top_cut:h - bot_cut, :]


def replace_keyframes_with_pptx_slides(
    keyframes: List[Keyframe],
    pptx_path: Path,
    work_dir: Path,
    min_match_score: Optional[float] = None,
) -> List[Keyframe]:
    """
    Replace captured video screenshots with crisp original slides from the lecture's .pptx file
    whenever a keyframe visually matches a static presentation slide.
    Frames showing embedded videos (including people/scenes inside slides), web browsers,
    or whiteboards are preserved untouched so video content is never replaced with a black box.
    """
    if not keyframes or not pptx_path or not pptx_path.exists() or pptx_path.suffix.lower() != ".pptx":
        return keyframes

    rendered_slides, is_native = render_pptx_slides_to_images(pptx_path, work_dir)
    if not rendered_slides:
        print("      [Slides] Could not render .pptx slides; keeping video keyframes.", flush=True)
        return keyframes

    video_slide_nums = get_pptx_video_slide_numbers(pptx_path)
    effective_thresh = min_match_score if min_match_score is not None else (0.42 if is_native else 0.30)

    slide_templates: List[Tuple[int, Path, np.ndarray, bool]] = []
    for slide_num, img_p in rendered_slides:
        bgr = cv2.imread(str(img_p))
        if bgr is not None:
            has_black_box = (slide_num in video_slide_nums) or _has_large_black_box(bgr)
            slide_templates.append((slide_num, img_p, bgr, has_black_box))

    if not slide_templates:
        return keyframes

    replaced_dir = work_dir / "pptx_matched_keyframes"
    replaced_dir.mkdir(parents=True, exist_ok=True)

    updated: List[Keyframe] = []
    replaced_count = 0
    preserved_video_count = 0
    last_matched_slide_num: Optional[int] = None
    reject_streak: int = 0

    for kf in keyframes:
        if kf.image_path is None:
            # Discussion-break marker: keep positional memory, teacher resumes the same slide order.
            updated.append(kf)
            continue
        if not kf.image_path.exists():
            last_matched_slide_num = None
            reject_streak = 0
            updated.append(kf)
            continue

        frame_bgr = cv2.imread(str(kf.image_path))
        if frame_bgr is None:
            updated.append(kf)
            continue

        # Crop Zoom top toolbar + bottom player strip so a covered slide still matches cleanly.
        frame_core = _crop_zoom_chrome(frame_bgr)
        f_gray_c, f_grad_c = _prepare_gray_and_edges(frame_core, 640, 360)
        f_gray_f, f_grad_f = _prepare_gray_and_edges(frame_bgr, 640, 360)

        best_slide_num = -1
        best_slide_path: Optional[Path] = None
        best_slide_has_black_box = False
        best_score = -1.0
        second_score = -1.0

        scores_by_slide: Dict[int, float] = {}
        paths_by_slide: Dict[int, Tuple[Path, bool]] = {}
        for slide_num, slide_p, slide_bgr, has_black_box in slide_templates:
            sc_c = _score_frame_against_slide(f_gray_c, f_grad_c, slide_bgr, is_native_render=is_native)
            sc_f = _score_frame_against_slide(f_gray_f, f_grad_f, slide_bgr, is_native_render=is_native)
            sc = sc_c if sc_c > sc_f else sc_f
            scores_by_slide[slide_num] = sc
            paths_by_slide[slide_num] = (slide_p, has_black_box)
            if sc > best_score:
                best_score = sc
                best_slide_num = slide_num
                best_slide_path = slide_p
                best_slide_has_black_box = has_black_box
            elif sc > second_score:
                second_score = sc

        if last_matched_slide_num is not None and best_slide_num > last_matched_slide_num + 4:
            near_lo = last_matched_slide_num - 2
            near_hi = last_matched_slide_num + 3
            for alt_num in sorted(scores_by_slide.keys()):
                if near_lo <= alt_num <= near_hi and alt_num != last_matched_slide_num:
                    alt_sc = scores_by_slide[alt_num]
                    if alt_sc >= best_score - 0.04 and alt_sc >= effective_thresh:
                        best_slide_num = alt_num
                        best_slide_path, best_slide_has_black_box = paths_by_slide[alt_num]
                        # keep best_score as-is (higher of the two)
                        break
        others = [v for n, v in scores_by_slide.items() if n != best_slide_num]
        second_score = max(others) if others else -1.0
        gap_val = max(0.0, best_score - second_score)

        if last_matched_slide_num is None:
            required_gap = 0.06
        else:
            _delta = best_slide_num - last_matched_slide_num
            if _delta == 0:
                required_gap = 0.0
            elif 1 <= _delta <= 3:
                required_gap = 0.02
            elif -2 <= _delta <= -1:
                required_gap = 0.03
            elif -4 <= _delta <= -3:
                required_gap = 0.06
            elif 4 <= _delta <= 6:
                required_gap = 0.08
            else:
                required_gap = 0.15
        gap_ok = gap_val >= required_gap
        if best_slide_path is not None and best_score >= effective_thresh and gap_ok:
            # Never overwrite a live video keyframe with a .pptx slide whose video area renders as a black rectangle.
            # Note: a *dark scene inside the video* no longer triggers _has_large_black_box (variance check),
            # so we correctly preserve playing-video frames instead of replacing them with a black slide.
            if best_slide_has_black_box and not _has_large_black_box(frame_bgr):
                # Live video over a .pptx video-slide (black placeholder).
                # We don't substitute the image, but the teacher is still ON this slide,
                # so positional memory must stay aligned with best_slide_num.
                last_matched_slide_num = best_slide_num
                reject_streak = 0
                preserved_video_count += 1
                updated.append(kf)
                continue

            if last_matched_slide_num == best_slide_num:
                reject_streak = 0
                continue

            out_jpg = replaced_dir / f"slide_{best_slide_num:03d}_{len(updated) + 1:03d}.jpg"
            w, h = _save_clean_slide_jpeg(best_slide_path, out_jpg)
            updated.append(
                Keyframe(
                    timestamp=kf.timestamp,
                    image_path=out_jpg,
                    width=w,
                    height=h,
                    label=f"Slide {best_slide_num}",
                )
            )
            last_matched_slide_num = best_slide_num
            reject_streak = 0
            replaced_count += 1
        else:
            reject_streak += 1
            if reject_streak >= 4:
                last_matched_slide_num = None
                reject_streak = 0
            updated.append(kf)

    print(
        f"[3/4] Matched {replaced_count} slides from presentation "
        f"({len(slide_templates)} total in deck).",
        flush=True,
    )
    return updated