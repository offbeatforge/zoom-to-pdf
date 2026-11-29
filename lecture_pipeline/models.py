"""Data structures shared across transcription, slide extraction, and PDF generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class WordTimestamp:
    start: float
    end: float
    word: str


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    words: List[WordTimestamp] = field(default_factory=list)


@dataclass
class VttCue:
    start: float
    end: float
    speaker: str
    text: str


@dataclass
class Keyframe:
    timestamp: float
    image_path: Optional[Path]
    width: int = 0
    height: int = 0
    label: str = ""


@dataclass
class FrameFeatures:
    flat_canvas_ratio: float
    razor_edge_ratio: float
    active_edge_rows_ratio: float
    skin_ratio: float
    center_skin_ratio: float
    mean_lum: float
    std_lum: float
    max_face_area_ratio: float
    total_face_area_ratio: float
    max_face_height_ratio: float
    pillarbox_ratio: float
    texture_noise_ratio: float
    dominant_color_ratio: float
