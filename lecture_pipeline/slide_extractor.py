"""Smart slide & whiteboard keyframe extraction with NVDEC decoding, embedded-video scene sampling, dHash deduplication, and Zoom webcam filtering."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .media_utils import open_video_safe
from .models import FrameFeatures, Keyframe


# Screen-mode states with time-based hysteresis (avoids brief webcam flickers leaking into PDF)
STATE_SCREEN_SHARE = "screen_share"
STATE_CAMERA_ONLY = "camera_only"
STATE_MIN_STREAK = 2        # consecutive samples required to flip state (~7 s @ 3.5 s interval)
VIDEO_STARTUP_DELAY_SEC = 3.5  # ignore embedded-video frames while player OSD is still visible


def _filter_mode_label(filter_camera: bool, camera_filter_level: float) -> str:
    if not filter_camera or camera_filter_level <= 0.0:
        return "Off"
    if camera_filter_level >= 75.0:
        return f"Strict ({camera_filter_level:.0f}%)"
    return f"Balanced ({camera_filter_level:.0f}%)"


def _load_face_cascades() -> List[cv2.CascadeClassifier]:
    cascades: List[cv2.CascadeClassifier] = []
    haar_dir = Path(getattr(cv2.data, "haarcascades", ""))
    for fname in (
        "haarcascade_frontalface_alt2.xml",
        "haarcascade_frontalface_default.xml",
        "haarcascade_frontalface_alt.xml",
        "haarcascade_profileface.xml",
    ):
        fpath = haar_dir / fname
        if fpath.exists():
            clf = cv2.CascadeClassifier(str(fpath))
            if not clf.empty():
                cascades.append(clf)
    return cascades


def _to_analysis_gray(frame_bgr: np.ndarray, size: Tuple[int, int] = (480, 270)) -> np.ndarray:
    small = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (3, 3), 0)


def _compute_dhash(gray_270x480: np.ndarray, overlay_mask: np.ndarray) -> int:
    """Compute a 64-bit difference hash (dHash) on the core content area, ignoring top Zoom bar & bottom player controls."""
    masked = gray_270x480.copy()
    masked[overlay_mask < 0.5] = 128
    cropped = masked[35:235, 20:460]
    tiny = cv2.resize(cropped, (9, 8), interpolation=cv2.INTER_AREA)
    diff = tiny[:, 1:] > tiny[:, :-1]
    bits = diff.flatten()
    h_val = 0
    for b in bits:
        h_val = (h_val << 1) | int(b)
    return h_val


def _hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def _has_zoom_top_toolbar(gray_270x480: np.ndarray) -> bool:
    """Detect Zoom's dark floating screen-share control pill ('You are screen sharing | Stop Share') at top center."""
    top_pill = gray_270x480[2:22, 130:350]
    below_pill = gray_270x480[26:46, 130:350]
    dark_ratio = float(np.mean(top_pill < 52))
    below_lum = float(np.mean(below_pill))
    top_lum = float(np.mean(top_pill))
    return dark_ratio >= 0.45 and (below_lum - top_lum) >= 35.0


def _has_video_player_controls(gray_270x480: np.ndarray) -> bool:
    """
    Detect embedded HTML5 video player OSD:
      - dark bottom progress strip with a bright accent (progress handle / time text)
      - centered bright pause (||) or play triangle icon
    """
    bottom = gray_270x480[246:268, 30:450]
    if bottom.size:
        bottom_dark = float(np.mean(bottom < 48))
        bottom_bright_accent = float(np.mean(bottom > 165))
        if bottom_dark >= 0.50 and 0.015 <= bottom_bright_accent <= 0.28:
            return True

    center = gray_270x480[112:160, 205:275]
    if center.size:
        center_bright = float(np.mean(center > 185))
        if 0.05 <= center_bright <= 0.40:
            left_half = float(np.mean(center[:, :center.shape[1] // 2] > 185))
            right_half = float(np.mean(center[:, center.shape[1] // 2:] > 185))
            if left_half >= 0.04 and right_half >= 0.04:
                return True
            if (left_half >= 0.06) != (right_half >= 0.06):
                return True
    return False


def _is_blank_video_frame(gray_270x480: np.ndarray, overlay_mask: np.ndarray) -> bool:
    """True when the core content area is a flat one-tone blank (fade, white flash, letterbox fill)."""
    core = gray_270x480[35:235, 20:460]
    core_m = overlay_mask[35:235, 20:460] > 0.5
    valid = core[core_m]
    if valid.size < 1000:
        return True
    return float(np.std(valid)) < 8.0


def _has_screen_share_pip_overlay(gray_270x480: np.ndarray, overlay_mask: np.ndarray) -> bool:
    """
    Detect whether Zoom's floating speaker PiP thumbnail is currently overlaid in a corner.
    Zoom ONLY shows the corner PiP thumbnail while Screen Share is active.
    Geometric edge probes are gated on the dynamic mask confirming real motion in the top-right corner.
    """
    mask_has_dynamic_region = False
    if float(np.mean(overlay_mask)) < 0.98:
        pip_bool = overlay_mask < 0.5
        ys, xs = np.where(pip_bool)
        if len(ys) >= 40:
            mask_has_dynamic_region = True
            y0, y1 = int(np.min(ys)), int(np.max(ys))
            x0, x1 = int(np.min(xs)), int(np.max(xs))
            edge_scores: List[float] = []
            if 2 <= y0 <= 260:
                row_diff = np.abs(gray_270x480[y0, x0:x1].astype(np.int16) - gray_270x480[max(0, y0 - 2), x0:x1].astype(np.int16))
                edge_scores.append(float(np.mean(row_diff >= 18)))
            if 2 <= y1 < 268:
                row_diff = np.abs(gray_270x480[y1, x0:x1].astype(np.int16) - gray_270x480[min(269, y1 + 2), x0:x1].astype(np.int16))
                edge_scores.append(float(np.mean(row_diff >= 18)))
            if 2 <= x0 <= 470:
                col_diff = np.abs(gray_270x480[y0:y1, x0].astype(np.int16) - gray_270x480[y0:y1, max(0, x0 - 2)].astype(np.int16))
                edge_scores.append(float(np.mean(col_diff >= 18)))
            if edge_scores and max(edge_scores) >= 0.55:
                return True

    if not mask_has_dynamic_region:
        corner_mask = overlay_mask[2:78, 370:480]
        if float(np.mean(corner_mask < 0.5)) < 0.15:
            return False

    for x_left in range(365, 405, 8):
        for y_bot in range(54, 78, 6):
            v_edge = np.abs(gray_270x480[4:y_bot, x_left].astype(np.int16) - gray_270x480[4:y_bot, x_left - 2].astype(np.int16))
            h_edge = np.abs(gray_270x480[y_bot, x_left:476].astype(np.int16) - gray_270x480[y_bot + 2, x_left:476].astype(np.int16))
            if float(np.mean(v_edge >= 22)) >= 0.65 and float(np.mean(h_edge >= 22)) >= 0.65:
                return True

    return False


def _is_zoom_webcam_layout(gray_270x480: np.ndarray, strict: bool = False) -> Tuple[bool, str]:
    """
    Detect unmistakable Zoom participant webcam layouts:
    1) Gallery View grid (black top/bottom letterbox + black vertical/horizontal gutters between tiles)
    2) Speaker View full-width camera with bottom-left dark participant name pill.
       In Strict mode, relaxes pill contrast/edge guards slightly to catch faint badges & busy rooms.
    """
    h, w = gray_270x480.shape  # 270 x 480

    # 1. Zoom Gallery View grid
    top_band_black = float(np.mean(gray_270x480[:16, :] < 12))
    bot_band_black = float(np.mean(gray_270x480[h - 16:, :] < 12))
    mid_v_gutter = float(np.mean(gray_270x480[28:h - 28, w // 2 - 2:w // 2 + 3] < 12))
    mid_h_gutter = float(np.mean(gray_270x480[h // 2 - 2:h // 2 + 3, 20:w - 20] < 12))

    if top_band_black >= 0.85 and bot_band_black >= 0.85 and (mid_v_gutter >= 0.80 or mid_h_gutter >= 0.80):
        return True, "zoom-gallery-grid"

    if mid_v_gutter >= 0.88 and mid_h_gutter >= 0.88:
        return True, "zoom-2x2-gallery"

    # 2. Zoom Speaker View bottom-left participant name badge
    top_edge_cap = 0.085 if strict else 0.055
    badge_dark_min = 0.36 if strict else 0.45
    sharp_text_cap = 0.020 if strict else 0.012
    right_dark_cap = 0.34 if strict else 0.28

    top_strip_edges = float(
        np.mean(np.abs(np.diff(gray_270x480[2:20, 40:440].astype(np.int16), axis=0)) >= 32)
    )
    if top_strip_edges < top_edge_cap:
        for y_top in range(220, 256, 2):
            badge_roi = gray_270x480[y_top:y_top + 16, 0:165]
            right_strip = gray_270x480[y_top:y_top + 16, 170:465]
            badge_dark = float(np.mean(badge_roi < 52))
            badge_bright = float(np.mean(badge_roi > 150))
            right_dark = float(np.mean(right_strip < 48))
            if badge_dark >= badge_dark_min and 0.008 <= badge_bright <= 0.48 and right_dark < right_dark_cap:
                upper_mid = gray_270x480[30:130, 40:440]
                sharp_text_px = float(np.mean(np.abs(cv2.Laplacian(upper_mid, cv2.CV_16S, ksize=1)) >= 45))
                if sharp_text_px < sharp_text_cap:
                    return True, "zoom-speaker-nametag"

    return False, ""


def _core_change_ratio(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    mask: np.ndarray,
    pixel_thresh: int = 20,
) -> float:
    """Measure pixel change strictly in the core slide area (excluding top Zoom bar & bottom player controls)."""
    core_a = gray_a[35:235, 20:460]
    core_b = gray_b[35:235, 20:460]
    core_m = mask[35:235, 20:460]
    diff = cv2.absdiff(core_a, core_b)
    changed = (diff > pixel_thresh).astype(np.float32) * core_m
    denom = float(np.sum(core_m))
    if denom <= 0:
        return 0.0
    return float(np.sum(changed) / denom)


def _is_pre_video_black_player(gray_270x480: np.ndarray) -> bool:
    """Detect an embedded black video player rectangle inside a slide before playback starts."""
    core = gray_270x480[30:240, 24:456]
    very_dark_ratio = float(np.mean(core < 18))
    if very_dark_ratio < 0.32:
        return False
    dark_mask = (core < 20).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dark_mask)
    if num_labels <= 1:
        return False
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_box_ratio = float(np.max(areas)) / float(core.size)
    return max_box_ratio >= 0.28


def _measure_region_motion(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    mask: np.ndarray,
    pixel_thresh: int = 16,
) -> Tuple[float, float, Tuple[int, int, int, int], float]:
    """
    Analyze spatial distribution of frame-to-frame changes to distinguish:
    - A discrete slide flip (global uniform jump once)
    - An embedded video player / animation inside a shared screen (static slide/browser frame around moving player)
    - Fullscreen video or webcam motion.
    Returns:
      (core_motion_ratio, bbox_area_ratio, (y0, y1, x0, x1), border_static_ratio)
    """
    core_a = gray_a[32:238, 18:462]
    core_b = gray_b[32:238, 18:462]
    core_m = mask[32:238, 18:462] > 0.5
    diff = cv2.absdiff(core_a, core_b)
    active = (diff > pixel_thresh) & core_m
    denom = float(max(1, int(np.sum(core_m))))
    motion_ratio = float(np.sum(active)) / denom

    if motion_ratio < 0.008:
        return motion_ratio, 0.0, (0, 0, 0, 0), 1.0

    ys, xs = np.where(active)
    if len(ys) < 12:
        return motion_ratio, 0.0, (0, 0, 0, 0), 1.0

    y0, y1 = int(np.percentile(ys, 4)), int(np.percentile(ys, 96))
    x0, x1 = int(np.percentile(xs, 4)), int(np.percentile(xs, 96))
    bbox_h = max(1, y1 - y0)
    bbox_w = max(1, x1 - x0)
    bbox_area_ratio = float(bbox_h * bbox_w) / float(core_a.size)

    outside = core_m.copy()
    pad_y = max(4, int(bbox_h * 0.05))
    pad_x = max(4, int(bbox_w * 0.05))
    oy0 = max(0, y0 - pad_y)
    oy1 = min(core_a.shape[0], y1 + pad_y)
    ox0 = max(0, x0 - pad_x)
    ox1 = min(core_a.shape[1], x1 + pad_x)
    outside[oy0:oy1, ox0:ox1] = False
    outside_pixels = int(np.sum(outside))
    if outside_pixels >= 1500:
        outside_unchanged = float(np.sum((diff <= pixel_thresh) & outside)) / float(outside_pixels)
    else:
        border_mask = np.zeros_like(core_m)
        border_mask[:12, :] = True
        border_mask[-12:, :] = True
        border_mask[:, :14] = True
        border_mask[:, -14:] = True
        border_mask &= core_m
        b_pix = int(np.sum(border_mask))
        outside_unchanged = (
            float(np.sum((diff <= pixel_thresh) & border_mask)) / float(b_pix)
            if b_pix > 200
            else 0.0
        )

    return motion_ratio, bbox_area_ratio, (y0, y1, x0, x1), outside_unchanged


def _extract_sampled_frames_hwaccel(
    video_path: Path,
    temp_dir: Path,
    sample_interval: float,
    max_duration_sec: Optional[float],
    use_cuda_decode: bool = True,
) -> List[Tuple[float, Path]]:
    probe_dir = temp_dir / "probes"
    probe_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(probe_dir / "probe_%06d.jpg")

    fps_val = 1.0 / max(0.25, sample_interval)
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

    def run_ffmpeg_decode(hwaccel: bool) -> bool:
        for old in probe_dir.glob("probe_*.jpg"):
            old.unlink(missing_ok=True)
        cmd = ["ffmpeg", "-y", "-loglevel", "error"]
        if hwaccel:
            cmd.extend(["-hwaccel", "cuda"])
        cmd.extend(["-i", str(video_path)])
        if max_duration_sec is not None and max_duration_sec > 0:
            cmd.extend(["-t", f"{max_duration_sec:.3f}"])
        cmd.extend([
            "-vf",
            f"fps={fps_val:.6f}",
            "-q:v",
            "3",
            pattern,
        ])
        res = subprocess.run(cmd, capture_output=True, text=True, creationflags=creationflags)
        return res.returncode == 0 and any(probe_dir.glob("probe_*.jpg"))

    used_hw = False
    if use_cuda_decode:
        used_hw = run_ffmpeg_decode(hwaccel=True)
    if not used_hw:
        ok = run_ffmpeg_decode(hwaccel=False)
        if not ok:
            return []

    files = sorted(probe_dir.glob("probe_*.jpg"))

    result: List[Tuple[float, Path]] = []
    for idx, fpath in enumerate(files):
        ts = idx * sample_interval
        result.append((ts, fpath))
    return result


def _build_dynamic_overlay_mask_from_samples(
    samples: List[np.ndarray],
    grid_rows: int = 8,
    grid_cols: int = 8,
) -> np.ndarray:
    mask = np.ones((270, 480), dtype=np.float32)
    if len(samples) < 8:
        return mask

    h, w = samples[0].shape
    cell_h = h // grid_rows
    cell_w = w // grid_cols
    active_counts = np.zeros((grid_rows, grid_cols), dtype=np.int32)
    transitions = len(samples) - 1

    for idx in range(transitions):
        diff = cv2.absdiff(samples[idx], samples[idx + 1])
        for r in range(grid_rows):
            for c in range(grid_cols):
                y0, y1 = r * cell_h, (r + 1) * cell_h if r < grid_rows - 1 else h
                x0, x1 = c * cell_w, (c + 1) * cell_w if c < grid_cols - 1 else w
                cell_changed = float(np.mean(diff[y0:y1, x0:x1] > 18))
                if cell_changed > 0.04:
                    active_counts[r, c] += 1

    hot_cells = active_counts >= int(transitions * 0.55)
    hot_ratio = float(np.mean(hot_cells))
    if 0.0 < hot_ratio <= 0.35:
        for r in range(grid_rows):
            for c in range(grid_cols):
                if hot_cells[r, c]:
                    y0, y1 = r * cell_h, (r + 1) * cell_h if r < grid_rows - 1 else h
                    x0, x1 = c * cell_w, (c + 1) * cell_w if c < grid_cols - 1 else w
                    mask[y0:y1, x0:x1] = 0.0

    return mask


def _masked_change_ratio(gray_a: np.ndarray, gray_b: np.ndarray, mask: np.ndarray, pixel_thresh: int = 20) -> float:
    diff = cv2.absdiff(gray_a, gray_b)
    changed = (diff > pixel_thresh).astype(np.float32) * mask
    denom = float(np.sum(mask))
    if denom <= 0:
        return 0.0
    return float(np.sum(changed) / denom)


def extract_frame_features(
    frame_bgr: np.ndarray,
    overlay_mask: np.ndarray,
    face_cascades: List[cv2.CascadeClassifier],
) -> FrameFeatures:
    orig_h, orig_w = frame_bgr.shape[:2]
    target_w = 960
    target_h = max(240, int(round(orig_h * (target_w / max(1, orig_w)))))
    resized = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    mask_full = cv2.resize(overlay_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST) > 0.5

    y0, y1 = int(target_h * 0.06), int(target_h * 0.94)
    x0, x1 = int(target_w * 0.04), int(target_w * 0.96)
    crop = resized[y0:y1, x0:x1]
    crop_mask = mask_full[y0:y1, x0:x1]
    valid_count = int(np.sum(crop_mask))
    if valid_count < 1000:
        crop_mask = np.ones(crop.shape[:2], dtype=bool)
        valid_count = int(crop_mask.size)

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    ch_g, cw_g = gray.shape
    side_w = max(8, int(cw_g * 0.22))
    left_band = gray[:, :side_w]
    right_band = gray[:, cw_g - side_w:]
    pillarbox_ratio = 0.5 * (
        float(np.mean(left_band < 12)) + float(np.mean(right_band < 12))
    )

    non_black_mask = crop_mask & (gray >= 14)
    if int(np.sum(non_black_mask)) >= 1000:
        active_mask = non_black_mask
        active_count = int(np.sum(active_mask))
    else:
        active_mask = crop_mask
        active_count = valid_count

    valid_gray = gray[active_mask]

    hist = np.bincount(valid_gray, minlength=256).astype(np.float32)
    hist_win = np.convolve(hist, np.ones(5, dtype=np.float32), mode="same")
    mode_val = int(np.argmax(hist_win))
    dil = cv2.dilate(gray, np.ones((3, 3), np.uint8))
    ero = cv2.erode(gray, np.ones((3, 3), np.uint8))
    local_range = dil - ero
    in_mode = np.abs(gray.astype(np.int16) - mode_val) <= 2
    flat_canvas_ratio = float(np.sum(in_mode & (local_range <= 2) & active_mask) / active_count)

    texture_noise_ratio = float(
        np.sum((local_range >= 3) & (local_range <= 16) & active_mask) / active_count
    )

    q_bgr = (crop >> 4).astype(np.int32)
    color_codes = (q_bgr[:, :, 0] << 8) | (q_bgr[:, :, 1] << 4) | q_bgr[:, :, 2]
    valid_codes = color_codes[active_mask]
    color_hist = np.bincount(valid_codes, minlength=4096)
    dominant_color_ratio = float(np.max(color_hist) / active_count)

    lap = np.abs(cv2.Laplacian(gray, cv2.CV_16S, ksize=1))
    razor_mask = (lap >= 45) & active_mask
    razor_edge_ratio = float(np.sum(razor_mask) / active_count)

    band_h = max(1, gray.shape[0] // 20)
    active_bands = 0
    total_bands = 0
    for b in range(20):
        by0 = b * band_h
        by1 = (b + 1) * band_h if b < 19 else gray.shape[0]
        band_valid = int(np.sum(active_mask[by0:by1, :]))
        if band_valid < 100:
            continue
        total_bands += 1
        if float(np.sum(razor_mask[by0:by1, :]) / band_valid) >= 0.005:
            active_bands += 1
    active_edge_rows_ratio = active_bands / max(1, total_bands)

    ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    skin_mask = (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127) & active_mask
    skin_ratio = float(np.sum(skin_mask) / active_count)

    ch_s, cw_s = skin_mask.shape
    cy0, cy1 = int(ch_s * 0.05), int(ch_s * 0.85)
    cx0, cx1 = int(cw_s * 0.27), int(cw_s * 0.73)
    center_valid = int(np.sum(active_mask[cy0:cy1, cx0:cx1]))
    center_skin_ratio = (
        float(np.sum(skin_mask[cy0:cy1, cx0:cx1]) / center_valid)
        if center_valid > 200
        else skin_ratio
    )

    mean_lum = float(np.mean(valid_gray))
    std_lum = float(np.std(valid_gray))

    max_face_area_ratio = 0.0
    total_face_area_ratio = 0.0
    max_face_height_ratio = 0.0
    if face_cascades:
        face_gray = cv2.equalizeHist(gray)
        face_gray[~active_mask] = 128
        ch, cw = face_gray.shape
        active_area = float(max(1, active_count))
        min_dim = max(32, int(round(ch * 0.075)))

        detected_boxes: List[Tuple[int, int, int, int]] = []
        for clf in face_cascades:
            faces = clf.detectMultiScale(
                face_gray,
                scaleFactor=1.10,
                minNeighbors=4,
                minSize=(min_dim, min_dim),
            )
            if len(faces) > 0:
                detected_boxes.extend(tuple(map(int, box)) for box in faces)

        if detected_boxes:
            areas = [(fw * fh) / active_area for (_, _, fw, fh) in detected_boxes]
            heights = [fh / float(ch) for (_, _, _, fh) in detected_boxes]
            max_face_area_ratio = float(max(areas))
            total_face_area_ratio = float(min(1.0, sum(areas)))
            max_face_height_ratio = float(max(heights))

    return FrameFeatures(
        flat_canvas_ratio=flat_canvas_ratio,
        razor_edge_ratio=razor_edge_ratio,
        active_edge_rows_ratio=active_edge_rows_ratio,
        skin_ratio=skin_ratio,
        center_skin_ratio=center_skin_ratio,
        mean_lum=mean_lum,
        std_lum=std_lum,
        max_face_area_ratio=max_face_area_ratio,
        total_face_area_ratio=total_face_area_ratio,
        max_face_height_ratio=max_face_height_ratio,
        pillarbox_ratio=pillarbox_ratio,
        texture_noise_ratio=texture_noise_ratio,
        dominant_color_ratio=dominant_color_ratio,
    )


def classify_junk_camera_frame(
    feats: FrameFeatures,
    local_motion: float = 0.0,
    filter_level: float = 50.0,
) -> Tuple[bool, str]:
    """
    Classify whether a frame is a Zoom participant webcam / blank screen.
    3 calibrated operating modes:
      - 0   (Off):      disabled, keeps all frames
      - 50  (Balanced): default calibrated sensitivity
      - 100 (Strict):   aggressive webcam removal (tighter face, blurred-bg, and low-edge checks)
    """
    if filter_level <= 0.0:
        return False, "disabled"

    strict_mode = filter_level >= 75.0
    delta = (max(0.0, min(100.0, filter_level)) - 50.0) / 50.0
    scale_thresh = max(0.45, 1.0 - 0.45 * delta)

    if feats.std_lum < 6.0:
        return True, "blank-screen"
    if feats.mean_lum < 34.0 and feats.razor_edge_ratio < 0.012 and feats.active_edge_rows_ratio < 0.25:
        return True, "camera-off-dark-screen"

    if feats.pillarbox_ratio >= 0.72 and (
        feats.center_skin_ratio >= 0.05 * scale_thresh
        or feats.skin_ratio >= 0.035 * scale_thresh
        or feats.max_face_height_ratio >= 0.09 * scale_thresh
    ):
        return True, "portrait-phone-camera"

    # Zoom Virtual Background Blur: strong face/silhouette present, background heavily smoothed.
    # In Strict mode, widens the razor/row/luminance ceiling to catch semi-blurred & brightly lit rooms.
    is_face_present = (
        feats.center_skin_ratio >= 0.05 * scale_thresh
        or feats.max_face_height_ratio >= 0.08 * scale_thresh
        or feats.max_face_area_ratio >= 0.010 * scale_thresh
        or feats.skin_ratio >= 0.045 * scale_thresh
    )
    blur_razor_cap = 0.026 if strict_mode else 0.018
    blur_rows_cap = 0.42 if strict_mode else 0.32
    blur_noise_cap = 0.28 if strict_mode else 0.22
    blur_flat_min = 0.34 if strict_mode else 0.42
    blur_dom_min = 0.24 if strict_mode else 0.30
    blur_std_cap = 72.0 if strict_mode else 62.0

    is_blurred_background = (
        feats.razor_edge_ratio < blur_razor_cap
        and feats.active_edge_rows_ratio < blur_rows_cap
        and feats.texture_noise_ratio < blur_noise_cap
        and feats.flat_canvas_ratio >= blur_flat_min
        and feats.dominant_color_ratio >= blur_dom_min
        and feats.std_lum < blur_std_cap
    )
    if is_face_present and is_blurred_background:
        return True, "zoom-blurred-bg-webcam"

    # Strict-mode extra guard: any clear face with low text/table edge density is rejected as a webcam
    if strict_mode and (
        (
            feats.max_face_height_ratio >= 0.09
            or feats.max_face_area_ratio >= 0.010
            or feats.center_skin_ratio >= 0.065
        )
        and feats.razor_edge_ratio < 0.028
        and feats.active_edge_rows_ratio < 0.45
    ):
        return True, "strict-webcam-face-low-text"

    ui_guard_scale = max(0.65, 1.0 - 0.30 * max(0.0, delta))
    is_rich_digital_ui = (
        feats.flat_canvas_ratio >= 0.30
        and feats.dominant_color_ratio >= 0.35
        and feats.razor_edge_ratio >= 0.025
        and feats.active_edge_rows_ratio >= 0.50
        and feats.texture_noise_ratio < 0.24
        and feats.max_face_height_ratio < 0.22 * ui_guard_scale
        and feats.max_face_area_ratio < 0.045 * ui_guard_scale
        and local_motion < 0.015
    )
    is_web_ui_with_avatar = (
        feats.flat_canvas_ratio >= 0.30
        and feats.dominant_color_ratio >= 0.18
        and feats.razor_edge_ratio >= (0.020 if strict_mode else 0.014)
        and feats.active_edge_rows_ratio >= (0.40 if strict_mode else 0.32)
        and feats.texture_noise_ratio < 0.25
        and feats.max_face_height_ratio < 0.25 * ui_guard_scale
        and feats.max_face_area_ratio < 0.055 * ui_guard_scale
        and feats.center_skin_ratio < 0.14 * ui_guard_scale
        and local_motion < 0.012
    )
    if is_rich_digital_ui or is_web_ui_with_avatar:
        return False, "web-ui-content"

    if (
        feats.center_skin_ratio >= 0.12 * scale_thresh
        and feats.dominant_color_ratio < 0.24 + 0.10 * max(0.0, delta)
        and feats.texture_noise_ratio >= 0.26 * scale_thresh
    ):
        return True, "talking-head-cluttered-room"

    if (
        (
            feats.max_face_height_ratio >= 0.11 * scale_thresh
            or feats.max_face_area_ratio >= 0.012 * scale_thresh
            or feats.total_face_area_ratio >= 0.026 * scale_thresh
        )
        and feats.dominant_color_ratio < 0.30 + 0.16 * max(0.0, delta)
    ):
        return True, "speaker-camera-face"

    if (
        feats.center_skin_ratio >= 0.045 * scale_thresh
        and feats.texture_noise_ratio >= 0.18 * scale_thresh
        and feats.razor_edge_ratio < (0.028 if strict_mode else 0.022)
    ):
        return True, "speaker-plain-wall-webcam"

    has_no_large_speaker = (
        feats.max_face_height_ratio < 0.12 * scale_thresh
        and feats.max_face_area_ratio < 0.015 * scale_thresh
        and feats.center_skin_ratio < 0.08 * scale_thresh
    )
    is_digital_slide_or_ui = (
        feats.flat_canvas_ratio >= 0.34
        and feats.dominant_color_ratio >= 0.22
        and feats.razor_edge_ratio >= 0.010
        and feats.active_edge_rows_ratio >= 0.22
        and feats.texture_noise_ratio < 0.26
        and has_no_large_speaker
    )
    is_clean_whiteboard = (
        feats.flat_canvas_ratio >= 0.74
        and feats.dominant_color_ratio >= 0.45
        and feats.razor_edge_ratio >= 0.002
        and feats.mean_lum >= 45.0
        and has_no_large_speaker
    )
    if is_digital_slide_or_ui or is_clean_whiteboard:
        return False, "screen-content"

    if feats.center_skin_ratio >= 0.10 * scale_thresh and feats.flat_canvas_ratio < 0.58 + 0.14 * max(0.0, delta):
        return True, "speaker-center-skin"

    if feats.flat_canvas_ratio < 0.32 + 0.10 * max(0.0, delta) and feats.razor_edge_ratio < (0.020 if strict_mode else 0.015):
        if (
            feats.skin_ratio >= 0.030 * scale_thresh
            or local_motion >= 0.003 * scale_thresh
            or feats.razor_edge_ratio < 0.003
        ):
            return True, "webcam-soft-imagery"

    if (
        feats.dominant_color_ratio < 0.18 + 0.08 * max(0.0, delta)
        and feats.texture_noise_ratio >= 0.34 * scale_thresh
        and feats.skin_ratio >= 0.035 * scale_thresh
    ):
        return True, "natural-camera-scene"

    if feats.active_edge_rows_ratio < (0.32 if strict_mode else 0.25) and local_motion >= 0.008 * scale_thresh:
        return True, "live-camera-virtual-bg"

    return False, "kept"


def _save_keyframe_jpeg(
    frame_bgr: np.ndarray,
    out_path: Path,
    max_width: int = 1600,
    quality: int = 82,
) -> Tuple[int, int]:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    w, h = img.size
    if w > max_width:
        new_h = int(round(h * (max_width / w)))
        img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)
        w, h = img.size
    img.save(out_path, format="JPEG", quality=quality, optimize=True)
    return w, h


def extract_keyframes(
    video_path: Path,
    temp_dir: Path,
    sample_interval: float = 3.5,
    change_threshold: float = 0.015,
    settle_threshold: float = 0.006,
    major_flip_threshold: float = 0.12,
    min_gap: float = 8.0,
    max_frames: int = 120,
    filter_camera: bool = True,
    camera_filter_level: float = 50.0,
    discussion_break_min_sec: float = 25.0,
    max_duration_sec: Optional[float] = None,
    use_cuda_decode: bool = True,
) -> Tuple[List[Keyframe], float]:
    effective_filter = filter_camera and (camera_filter_level > 0.0)
    strict_mode = effective_filter and (camera_filter_level >= 75.0)
    # In Strict mode: enter CAMERA_ONLY immediately on first webcam hit and require 3 clean samples to resume
    cam_enter_streak = 1 if strict_mode else STATE_MIN_STREAK
    cam_exit_streak = 3 if strict_mode else STATE_MIN_STREAK

    print(
        f"[3/4] Analyzing video for slides "
        f"(camera_filter={_filter_mode_label(filter_camera, camera_filter_level)})...",
        flush=True,
    )

    probe_items = _extract_sampled_frames_hwaccel(
        video_path=video_path,
        temp_dir=temp_dir,
        sample_interval=sample_interval,
        max_duration_sec=max_duration_sec,
        use_cuda_decode=use_cuda_decode,
    )

    use_sequential_probes = len(probe_items) > 0
    cap: Optional[cv2.VideoCapture] = None
    duration = 0.0

    if use_sequential_probes:
        duration = probe_items[-1][0] + sample_interval
        step_idx = np.linspace(0, len(probe_items) - 1, min(24, len(probe_items)), dtype=int)
        mask_samples: List[np.ndarray] = []
        for si in step_idx:
            img_s = cv2.imread(str(probe_items[int(si)][1]))
            if img_s is not None:
                mask_samples.append(_to_analysis_gray(img_s))
        mask = _build_dynamic_overlay_mask_from_samples(mask_samples)
    else:
        cap, _ = open_video_safe(video_path, temp_dir)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        full_duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0
        duration = (
            min(full_duration, max_duration_sec)
            if (max_duration_sec is not None and max_duration_sec > 0 and full_duration > 0)
            else (max_duration_sec if (max_duration_sec is not None and max_duration_sec > 0) else full_duration)
        )
        probe_count = 24
        times = np.linspace(duration * 0.05, duration * 0.95, probe_count) if duration >= 30 else []
        mask_samples = []
        for t_p in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t_p) * 1000.0)
            ok_p, frame_p = cap.read()
            if ok_p and frame_p is not None:
                mask_samples.append(_to_analysis_gray(frame_p))
        mask = _build_dynamic_overlay_mask_from_samples(mask_samples)

    face_cascades = _load_face_cascades() if effective_filter else []
    frames_dir = temp_dir / "keyframes"
    frames_dir.mkdir(parents=True, exist_ok=True)

    keyframes: List[Keyframe] = []
    committed_hashes: List[int] = []
    last_saved_gray: Optional[np.ndarray] = None
    last_saved_time: float = -999.0
    last_saved_had_zoom_bar: bool = False
    last_saved_was_pre_video_black: bool = False
    last_saved_img_kf_idx: Optional[int] = None

    prev_gray: Optional[np.ndarray] = None
    prev_frame: Optional[np.ndarray] = None
    prev_time: float = 0.0

    pending_change = False
    stable_steps = 0

    # Screen-mode state (with hysteresis)
    current_screen_state: str = STATE_SCREEN_SHARE
    camera_streak: int = 0
    screen_streak: int = 0

    # Cached heavy frame features (avoids re-running face detection when the picture is stable)
    last_features: Optional[FrameFeatures] = None
    last_features_gray: Optional[np.ndarray] = None

    # Embedded-video playback state
    consecutive_motion_steps: int = 0
    embedded_video_active: bool = False
    embedded_video_static_steps: int = 0
    video_activation_time: float = -999.0
    last_video_scene_commit_time: float = -999.0
    video_scene_interval_sec: float = 50.0

    skipped_camera_count = 0
    skipped_duplicate_count = 0
    skipped_video_anim_count = 0
    camera_span_start: Optional[float] = None
    discussion_marker_added = False

    def close_camera_span_if_needed() -> None:
        nonlocal camera_span_start, discussion_marker_added
        camera_span_start = None
        discussion_marker_added = False

    def record_camera_sample(ts: float, is_screen_share_video: bool) -> None:
        nonlocal camera_span_start, discussion_marker_added
        if is_screen_share_video:
            return
        if camera_span_start is None:
            camera_span_start = ts
            discussion_marker_added = False
        elif (
            not discussion_marker_added
            and keyframes
            and (ts - camera_span_start) >= discussion_break_min_sec
        ):
            keyframes.append(
                Keyframe(
                    timestamp=camera_span_start,
                    image_path=None,
                    label="Discussion / Camera Only (Screen Share Paused)",
                )
            )
            discussion_marker_added = True

    def is_duplicate_slide(gray_270x480: np.ndarray, max_hamming: int = 2) -> bool:
        if not committed_hashes:
            return False
        cand_hash = _compute_dhash(gray_270x480, mask)
        for prev_h in committed_hashes:
            if _hamming_distance(cand_hash, prev_h) <= max_hamming:
                return True
        return False

    def get_or_compute_features(bgr: np.ndarray, gray: np.ndarray) -> FrameFeatures:
        """Cache expensive FrameFeatures when the frame is visually static."""
        nonlocal last_features, last_features_gray
        if last_features is not None and last_features_gray is not None:
            if _masked_change_ratio(last_features_gray, gray, mask) < 0.015:
                return last_features
        feats = extract_frame_features(bgr, mask, face_cascades)
        last_features = feats
        last_features_gray = gray
        return feats

    def upgrade_last_saved_frame(ts: float, bgr: np.ndarray, gray: np.ndarray) -> bool:
        nonlocal last_saved_gray, last_saved_time, last_saved_had_zoom_bar, last_saved_was_pre_video_black
        if last_saved_img_kf_idx is None or last_saved_img_kf_idx >= len(keyframes):
            return False
        target_kf = keyframes[last_saved_img_kf_idx]
        if target_kf.image_path is None:
            return False
        w, h = _save_keyframe_jpeg(bgr, target_kf.image_path)
        target_kf.timestamp = ts
        target_kf.width = w
        target_kf.height = h
        if committed_hashes:
            committed_hashes[-1] = _compute_dhash(gray, mask)
        last_saved_gray = gray
        last_saved_time = ts
        last_saved_had_zoom_bar = _has_zoom_top_toolbar(gray)
        last_saved_was_pre_video_black = _is_pre_video_black_player(gray)
        return True

    def try_commit_frame(
        ts: float,
        bgr: np.ndarray,
        gray: np.ndarray,
        local_motion: float,
        is_embedded_video_scene: bool = False,
        is_screen_share_video: bool = False,
    ) -> bool:
        nonlocal last_saved_gray, last_saved_time, pending_change, stable_steps
        nonlocal skipped_camera_count, skipped_duplicate_count
        nonlocal last_saved_had_zoom_bar, last_saved_was_pre_video_black, last_saved_img_kf_idx
        nonlocal current_screen_state, camera_streak, screen_streak

        # Always reject unmistakable Zoom Gallery View or Speaker Name-Badge layouts first
        is_zoom_cam, _ = _is_zoom_webcam_layout(gray, strict=strict_mode)
        if effective_filter and is_zoom_cam:
            camera_streak += 1
            screen_streak = 0
            if camera_streak >= cam_enter_streak:
                current_screen_state = STATE_CAMERA_ONLY
            skipped_camera_count += 1
            record_camera_sample(ts, is_screen_share_video=False)
            pending_change = False
            stable_steps = 0
            return False

        # If Zoom's floating speaker PiP thumbnail is present in the corner, Screen Share is active
        # (people shown on the shared screen are inside a presentation/video, NOT a participant webcam).
        pip_present = _has_screen_share_pip_overlay(gray, mask)
        if strict_mode:
            # In Strict mode require an explicit static shared-screen border around the video player
            is_confirmed_shared_screen_video = is_embedded_video_scene and is_screen_share_video
        else:
            is_confirmed_shared_screen_video = (is_embedded_video_scene and is_screen_share_video) or (
                pip_present and is_embedded_video_scene
            )

        if effective_filter and not is_confirmed_shared_screen_video:
            feats = get_or_compute_features(bgr, gray)
            is_junk, _ = classify_junk_camera_frame(
                feats,
                local_motion=local_motion,
                filter_level=camera_filter_level,
            )
            if is_junk:
                camera_streak += 1
                screen_streak = 0
                if camera_streak >= cam_enter_streak:
                    current_screen_state = STATE_CAMERA_ONLY
                skipped_camera_count += 1
                record_camera_sample(ts, is_screen_share_video=is_screen_share_video or pip_present)
                pending_change = False
                stable_steps = 0
                return False
            else:
                screen_streak += 1
                camera_streak = 0
                if screen_streak >= cam_exit_streak and current_screen_state == STATE_CAMERA_ONLY:
                    current_screen_state = STATE_SCREEN_SHARE

        # Hysteresis: while CAMERA_ONLY is still confirmed, do not commit anything
        if current_screen_state == STATE_CAMERA_ONLY:
            skipped_camera_count += 1
            record_camera_sample(ts, is_screen_share_video=is_screen_share_video or pip_present)
            pending_change = False
            stable_steps = 0
            return False

        close_camera_span_if_needed()

        has_zoom_bar = _has_zoom_top_toolbar(gray)
        is_black_player = _is_pre_video_black_player(gray)

        # Case A: Same slide, Zoom's dark top toolbar just disappeared -> upgrade frame in-place
        if (
            last_saved_gray is not None
            and last_saved_had_zoom_bar
            and not has_zoom_bar
            and (ts - last_saved_time) <= 60.0
            and _core_change_ratio(last_saved_gray, gray, mask) < 0.012
        ):
            upgrade_last_saved_frame(ts, bgr, gray)
            skipped_duplicate_count += 1
            pending_change = False
            stable_steps = 0
            return True

        # Case B: Previous saved frame was an empty black pre-video player box, and now video/slide started -> replace it
        if (
            last_saved_gray is not None
            and last_saved_was_pre_video_black
            and not is_black_player
            and (ts - last_saved_time) <= 45.0
        ):
            upgrade_last_saved_frame(ts, bgr, gray)
            pending_change = False
            stable_steps = 0
            return True

        # Case C: Core content area barely changed -> duplicate
        if last_saved_gray is not None and _core_change_ratio(last_saved_gray, gray, mask) < change_threshold:
            skipped_duplicate_count += 1
            pending_change = False
            stable_steps = 0
            return False

        dup_thresh = 6 if is_embedded_video_scene else 2
        if is_duplicate_slide(gray, max_hamming=dup_thresh):
            skipped_duplicate_count += 1
            last_saved_gray = gray
            last_saved_time = ts
            last_saved_had_zoom_bar = has_zoom_bar
            last_saved_was_pre_video_black = is_black_player
            pending_change = False
            stable_steps = 0
            return False

        img_idx = sum(1 for k in keyframes if k.image_path is not None) + 1
        img_path = frames_dir / f"frame_{img_idx:04d}.jpg"
        w, h = _save_keyframe_jpeg(bgr, img_path)
        keyframes.append(Keyframe(timestamp=ts, image_path=img_path, width=w, height=h))
        last_saved_img_kf_idx = len(keyframes) - 1
        committed_hashes.append(_compute_dhash(gray, mask))
        last_saved_gray = gray
        last_saved_time = ts
        last_saved_had_zoom_bar = has_zoom_bar
        last_saved_was_pre_video_black = is_black_player
        pending_change = False
        stable_steps = 0
        return True

    def frame_stream():
        if use_sequential_probes:
            for ts_item, fpath in probe_items:
                frm = cv2.imread(str(fpath))
                if frm is not None:
                    yield ts_item, frm
        else:
            assert cap is not None
            t_cur = 0.0
            while True:
                if duration > 0 and t_cur > duration + 0.5:
                    break
                cap.set(cv2.CAP_PROP_POS_MSEC, t_cur * 1000.0)
                ok_f, frm = cap.read()
                if not ok_f or frm is None:
                    break
                actual_t_f = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if duration > 0 and actual_t_f > duration + 0.5:
                    break
                if actual_t_f < prev_time and prev_gray is not None:
                    break
                yield actual_t_f, frm
                t_cur += sample_interval

    try:
        for actual_t, frame in frame_stream():
            gray = _to_analysis_gray(frame)
            diff_from_prev = _masked_change_ratio(prev_gray, gray, mask) if prev_gray is not None else 0.0
            fine_motion = (
                _masked_change_ratio(prev_gray, gray, mask, pixel_thresh=10)
                if prev_gray is not None
                else 0.0
            )

            # Immediately detect explicit Zoom webcam grid / name badge layouts
            is_zoom_cam_now, _ = _is_zoom_webcam_layout(gray, strict=strict_mode) if effective_filter else (False, "")
            if is_zoom_cam_now:
                embedded_video_active = False
                consecutive_motion_steps = 0
                camera_streak += 1
                screen_streak = 0
                if camera_streak >= cam_enter_streak:
                    current_screen_state = STATE_CAMERA_ONLY
                skipped_camera_count += 1
                record_camera_sample(actual_t, is_screen_share_video=False)
                pending_change = False
                stable_steps = 0
                prev_gray, prev_frame, prev_time = gray, frame, actual_t
                continue

            if last_saved_gray is None:
                if float(np.mean(gray)) > 8.0 or actual_t >= 6.0:
                    try_commit_frame(actual_t, frame, gray, local_motion=fine_motion)
                prev_gray, prev_frame, prev_time = gray, frame, actual_t
                continue

            # --- Embedded Video Playback State Machine ---
            motion_ratio, bbox_area, _cur_bbox, border_static = (
                _measure_region_motion(prev_gray, gray, mask, pixel_thresh=16)
                if prev_gray is not None
                else (0.0, 0.0, (0, 0, 0, 0), 1.0)
            )
            pip_visible = _has_screen_share_pip_overlay(gray, mask)

            # In Strict mode require static shared-screen border (never trust PiP corner alone for fullscreen motion)
            has_static_frame_border = border_static >= 0.62 and 0.10 <= bbox_area <= 0.95
            has_shared_screen_border = (
                has_static_frame_border
                if strict_mode
                else (has_static_frame_border or (pip_visible and bbox_area >= 0.12))
            )
            is_screen_share_video_motion = motion_ratio >= 0.015 and has_shared_screen_border

            if is_screen_share_video_motion:
                consecutive_motion_steps += 1
                embedded_video_static_steps = 0
                if consecutive_motion_steps >= 2 and not embedded_video_active:
                    embedded_video_active = True
                    video_activation_time = actual_t
                    last_video_scene_commit_time = -999.0
                    close_camera_span_if_needed()
            else:
                if embedded_video_active:
                    if border_static < 0.55 and (strict_mode or not pip_visible):
                        embedded_video_active = False
                        consecutive_motion_steps = 0
                    else:
                        embedded_video_static_steps += 1
                        if embedded_video_static_steps >= 3:
                            embedded_video_active = False
                            consecutive_motion_steps = 0
                else:
                    consecutive_motion_steps = 0

            if embedded_video_active and has_shared_screen_border:
                close_camera_span_if_needed()

                if (actual_t - video_activation_time) < VIDEO_STARTUP_DELAY_SEC:
                    skipped_video_anim_count += 1
                    pending_change = False
                    stable_steps = 0
                    prev_gray, prev_frame, prev_time = gray, frame, actual_t
                    continue

                if _has_video_player_controls(gray):
                    skipped_video_anim_count += 1
                    pending_change = False
                    stable_steps = 0
                    prev_gray, prev_frame, prev_time = gray, frame, actual_t
                    continue

                need_initial_poster = last_saved_was_pre_video_black or last_video_scene_commit_time < 0
                need_periodic_scene = (actual_t - last_video_scene_commit_time) >= video_scene_interval_sec
                need_scene_cut = (
                    (actual_t - last_video_scene_commit_time) >= 18.0
                    and last_saved_gray is not None
                    and _core_change_ratio(last_saved_gray, gray, mask) >= 0.30
                    and diff_from_prev <= 0.08
                )

                wants_commit = need_initial_poster or need_periodic_scene or need_scene_cut
                frame_is_blank = _is_blank_video_frame(gray, mask)

                if (
                    wants_commit
                    and not frame_is_blank
                    and not _is_pre_video_black_player(gray)
                ):
                    if try_commit_frame(
                        actual_t,
                        frame,
                        gray,
                        local_motion=0.0,
                        is_embedded_video_scene=True,
                        is_screen_share_video=True,
                    ):
                        last_video_scene_commit_time = actual_t
                    else:
                        skipped_video_anim_count += 1
                else:
                    skipped_video_anim_count += 1
                pending_change = False
                stable_steps = 0
                prev_gray, prev_frame, prev_time = gray, frame, actual_t
                continue

            # --- Standard Slide & Whiteboard Transition Logic ---
            diff_from_saved = _core_change_ratio(last_saved_gray, gray, mask)

            if (
                last_saved_had_zoom_bar
                and not _has_zoom_top_toolbar(gray)
                and diff_from_saved < 0.012
                and (actual_t - last_saved_time) <= 60.0
            ):
                try_commit_frame(actual_t, frame, gray, local_motion=fine_motion)
                prev_gray, prev_frame, prev_time = gray, frame, actual_t
                continue

            if diff_from_saved < change_threshold and not pending_change:
                close_camera_span_if_needed()
                prev_gray, prev_frame, prev_time = gray, frame, actual_t
                continue

            if effective_filter and diff_from_saved >= major_flip_threshold and diff_from_prev > settle_threshold:
                feats_probe = get_or_compute_features(frame, gray)
                is_junk_probe, _ = classify_junk_camera_frame(
                    feats_probe,
                    local_motion=fine_motion,
                    filter_level=camera_filter_level,
                )
                if is_junk_probe:
                    record_camera_sample(actual_t, is_screen_share_video=has_shared_screen_border)
                    prev_gray, prev_frame, prev_time = gray, frame, actual_t
                    continue

            if (
                pending_change
                and diff_from_prev >= major_flip_threshold
                and prev_frame is not None
                and (prev_time - last_saved_time) >= min_gap * 0.5
            ):
                prev_diff_saved = _core_change_ratio(last_saved_gray, prev_gray, mask)
                if prev_diff_saved >= change_threshold:
                    try_commit_frame(
                        prev_time,
                        prev_frame,
                        prev_gray,
                        local_motion=0.0,
                        is_screen_share_video=has_shared_screen_border,
                    )

            if diff_from_saved >= change_threshold:
                pending_change = True
                if diff_from_prev <= settle_threshold:
                    stable_steps += 1
                else:
                    stable_steps = 0

                gap_ok = (actual_t - last_saved_time) >= min_gap or diff_from_saved >= major_flip_threshold
                if stable_steps >= 1 and gap_ok:
                    try_commit_frame(
                        actual_t,
                        frame,
                        gray,
                        local_motion=fine_motion,
                        is_screen_share_video=_has_screen_share_pip_overlay(gray, mask),
                    )
            else:
                close_camera_span_if_needed()
                pending_change = False
                stable_steps = 0

            prev_gray, prev_frame, prev_time = gray, frame, actual_t

        if pending_change and prev_frame is not None and prev_gray is not None and last_saved_gray is not None:
            if _core_change_ratio(last_saved_gray, prev_gray, mask) >= change_threshold:
                try_commit_frame(prev_time, prev_frame, prev_gray, local_motion=0.0)
    finally:
        # Guarantee the VideoCapture handle is released even if the loop raises (Windows file lock / RAM leak).
        if cap is not None:
            cap.release()

    image_frames = [k for k in keyframes if k.image_path is not None]
    if len(image_frames) > max_frames:
        keep_ids = {id(image_frames[int(i * (len(image_frames) / max_frames))]) for i in range(max_frames)}
        keyframes = [k for k in keyframes if k.image_path is None or id(k) in keep_ids]

    img_count = sum(1 for k in keyframes if k.image_path is not None)
    print(f"      Captured {img_count} content keyframes.", flush=True)
    return keyframes, duration