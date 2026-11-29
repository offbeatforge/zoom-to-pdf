"""Tkinter desktop GUI for Zoom recording & local video lecture transcription."""

from __future__ import annotations

import ctypes
import os
import queue
import sys
import threading
import tkinter as tk
import tkinter.font as tkfont
import webbrowser
from PIL import Image, ImageTk, ImageDraw
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse


def _enable_windows_dpi_awareness() -> None:
    """Enable native High-DPI rendering on Windows before creating the Tk root window."""
    if sys.platform != "win32":
        return
    try:
        # PROCESS_SYSTEM_DPI_AWARE = 1 (crisp text & crisp ttk controls on High-DPI displays)
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
        except Exception:
            pass


from . import runner, settings_store
from . import version as app_version
from .config import (
    AUDIO_QUALITY_PROFILES,
    CAMERA_FILTER_MODES,
    DEFAULT_CAMERA_FILTER_LEVEL,
    GPU_PROFILES,
    LANGUAGE_OPTIONS,
    LLM_PROVIDERS,
    TRANSCRIPTION_METHODS,
    VIDEO_QUALITY_PROFILES,
    WHISPER_MODELS,
    camera_filter_level_to_mode,
    get_project_root,
    get_resource_root,
)
from .media_utils import (
    extract_clean_title,
    sanitize_filename,
)


def _measure_tk_text_px(widget: tk.Widget, text: str, font_spec: object = None) -> int:
    """Measure pixel width of text using Tk's native C renderer (accurate under Windows High-DPI)."""
    if not text:
        return 0
    if font_spec:
        try:
            return int(widget.tk.call("font", "measure", font_spec, text))
        except Exception:
            pass
    try:
        w_font = widget.cget("font")
        if w_font:
            return int(widget.tk.call("font", "measure", w_font, text))
    except Exception:
        pass
    try:
        return int(widget.tk.call("font", "measure", "TkDefaultFont", text))
    except Exception:
        return len(text) * 9


class _OverflowTooltip:
    """
    Show a floating tooltip when a widget's visible text overflows its width
    (or always if static_text is given).
    For ttk.Combobox, also attaches to the internal dropdown Listbox so clipped
    options inside the opened dropdown show their full text on hover.
    """

    def __init__(
        self,
        widget: tk.Widget,
        text_var: Optional[tk.StringVar] = None,
        static_text: Optional[str] = None,
        delay_ms: int = 300,
        always_show: bool = False,
    ) -> None:
        self.widget = widget
        self.text_var = text_var
        self.static_text = static_text
        self.delay_ms = delay_ms
        self.always_show = always_show
        self._after_id: Optional[str] = None
        self._tip_win: Optional[tk.Toplevel] = None
        self._popdown_bound: bool = False
        self._popdown_path: str = ""
        self._lb_path: str = ""
        self._last_popdown_idx: Optional[str] = None

        widget.bind("<Enter>", self._on_enter, add="+")
        widget.bind("<Leave>", self._on_leave, add="+")
        widget.bind("<ButtonPress>", self._on_button_press, add="+")
        widget.bind("<KeyPress>", self._on_leave, add="+")
        widget.bind("<Destroy>", self._on_leave, add="+")

        if isinstance(widget, ttk.Combobox):
            widget.bind("<<ComboboxSelected>>", self._on_leave, add="+")
            widget.bind("<FocusOut>", self._on_leave, add="+")
            widget.after_idle(self._ensure_popdown_bound)

    def _get_dpi_scale(self) -> float:
        try:
            return max(1.0, float(self.widget.winfo_fpixels("1i")) / 96.0)
        except Exception:
            return 1.0

    def _ensure_popdown_bound(self) -> None:
        if self._popdown_bound or not isinstance(self.widget, ttk.Combobox):
            return
        if not self.widget.winfo_exists():
            return
        try:
            popdown = str(self.widget.tk.call("ttk::combobox::PopdownWindow", str(self.widget)))
            lb_path = f"{popdown}.f.l"
            if not int(self.widget.tk.call("winfo", "exists", lb_path)):
                return
            self._popdown_path = popdown
            self._lb_path = lb_path

            cb_motion = self.widget.register(self._on_popdown_motion)
            cb_leave = self.widget.register(self._on_popdown_leave)
            self.widget.tk.call("bind", lb_path, "<Motion>", f"+{cb_motion} %y %X %Y")
            self.widget.tk.call("bind", lb_path, "<Leave>", f"+{cb_leave}")
            self.widget.tk.call("bind", lb_path, "<ButtonRelease-1>", f"+{cb_leave}")
            self.widget.tk.call("bind", popdown, "<Unmap>", f"+{cb_leave}")
            self._popdown_bound = True
        except Exception:
            pass

    def _on_popdown_motion(self, y_str: str, x_root_str: str, y_root_str: str) -> None:
        if not self._lb_path or not self.widget.winfo_exists():
            return
        try:
            y = int(float(y_str))
            x_root = int(float(x_root_str))
            y_root = int(float(y_root_str))
            idx_str = str(self.widget.tk.call(self._lb_path, "nearest", y))
            bbox = self.widget.tk.call(self._lb_path, "bbox", idx_str)
            if not bbox:
                self._on_popdown_leave()
                return
            item_text = str(self.widget.tk.call(self._lb_path, "get", idx_str)).strip()
            if not item_text:
                self._on_popdown_leave()
                return

            lb_w = int(self.widget.tk.call("winfo", "width", self._lb_path))
            lb_font = self.widget.tk.call(self._lb_path, "cget", "-font")
            text_px = _measure_tk_text_px(self.widget, item_text, font_spec=lb_font)
            pad_px = int(round(12 * self._get_dpi_scale()))

            if text_px <= max(10, lb_w - pad_px):
                self._on_popdown_leave()
                return

            if self._last_popdown_idx == idx_str and self._tip_win is not None:
                return

            self._last_popdown_idx = idx_str
            lb_root_x = int(self.widget.tk.call("winfo", "rootx", self._lb_path))
            self._show(item_text, anchor_x=lb_root_x + 4, anchor_y=y_root + 18, fallback_above_y=y_root - 10)
        except Exception:
            self._on_popdown_leave()

    def _on_popdown_leave(self) -> None:
        self._last_popdown_idx = None
        self._hide()

    def _get_text(self) -> str:
        if self.static_text is not None:
            return self.static_text
        if isinstance(self.widget, (ttk.Entry, tk.Entry)) and not isinstance(self.widget, ttk.Combobox) and self.widget.cget("show"):
            return str(self.widget.cget("show")) * len(self.widget.get())
        if self.text_var is not None:
            return self.text_var.get().strip()
        if isinstance(self.widget, (ttk.Entry, tk.Entry, ttk.Combobox)):
            return str(self.widget.get()).strip()
        try:
            return str(self.widget.cget("text")).strip()
        except Exception:
            return ""

    def _is_overflowing(self, text: str) -> bool:
        if not text:
            return False
        if self.static_text is not None or self.always_show:
            return True
        w = self.widget.winfo_width()
        if w <= 10:
            return False

        text_px = _measure_tk_text_px(self.widget, text)
        dpi_scale = self._get_dpi_scale()

        if isinstance(self.widget, ttk.Combobox):
            chrome_px = int(round(32 * dpi_scale))
        elif isinstance(self.widget, (ttk.Entry, tk.Entry)):
            chrome_px = int(round(14 * dpi_scale))
        else:
            chrome_px = int(round(6 * dpi_scale))

        return text_px > max(10, w - chrome_px)

    def _on_button_press(self, _event: tk.Event) -> None:
        if isinstance(self.widget, ttk.Combobox) and not self._popdown_bound:
            self._ensure_popdown_bound()
        self._on_leave()

    def _on_enter(self, _event: tk.Event) -> None:
        self._cancel()
        self._after_id = self.widget.after(self.delay_ms, self._maybe_show)

    def _on_leave(self, _event: Optional[tk.Event] = None) -> None:
        self._cancel()
        self._last_popdown_idx = None
        self._hide()

    def _cancel(self) -> None:
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _maybe_show(self) -> None:
        self._after_id = None
        if not self.widget.winfo_exists():
            return
        text = self._get_text()
        if not self._is_overflowing(text):
            return
        anchor_x = self.widget.winfo_rootx() + 4
        anchor_y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        above_y = self.widget.winfo_rooty() - 4
        self._show(text, anchor_x=anchor_x, anchor_y=anchor_y, fallback_above_y=above_y)

    def _show(
        self,
        text: str,
        anchor_x: int,
        anchor_y: int,
        fallback_above_y: int,
    ) -> None:
        self._hide()
        tip = tk.Toplevel(self.widget)
        tip.wm_overrideredirect(True)
        try:
            tip.wm_attributes("-topmost", True)
        except Exception:
            pass

        lbl = tk.Label(
            tip,
            text=text,
            justify=tk.LEFT,
            background="#FFFBEB",
            foreground="#1E293B",
            relief=tk.SOLID,
            borderwidth=1,
            font=("Segoe UI", 8),
            padx=6,
            pady=3,
            wraplength=560,
        )
        if self.always_show and self.text_var is not None:
            lbl.configure(textvariable=self.text_var)
        lbl.pack()
        tip.update_idletasks()

        tw = tip.winfo_reqwidth()
        th = tip.winfo_reqheight()
        sw = self.widget.winfo_screenwidth()
        sh = self.widget.winfo_screenheight()

        x = anchor_x
        y = anchor_y
        if x + tw > sw - 12:
            x = max(8, sw - tw - 12)
        if y + th > sh - 12:
            y = max(8, fallback_above_y - th)

        tip.wm_geometry(f"+{x}+{y}")
        self._tip_win = tip

    def _hide(self) -> None:
        if self._tip_win is not None:
            try:
                self._tip_win.destroy()
            except Exception:
                pass
            self._tip_win = None


class _RoundedProgress(tk.Canvas):
    """One track and one fill; redraw only when size or value changes."""
    def __init__(self, parent, variable):
        super().__init__(parent, width=100, height=10, bg="white",
                         bd=0, highlightthickness=0, takefocus=False)
        self._variable = variable
        self._track = self.create_polygon(0, 0, 0, 0, fill="#E1E8F5", outline="")
        self._fill = self.create_polygon(0, 0, 0, 0, fill="#1769E8", outline="", state="hidden")
        self._last = None
        self._trace = variable.trace_add("write", self._redraw)
        self.bind("<Configure>", self._redraw, add="+")
        self.bind("<Destroy>", self._cleanup, add="+")

    @staticmethod
    def _capsule(width, height):
        from math import cos, sin, pi
        radius = min(width, height) / 2
        cy = height / 2
        points = []
        for cx, start in ((width-radius, -pi/2), (radius, pi/2)):
            for i in range(13):
                angle = start + pi*i/12
                points.extend((cx + radius*cos(angle), cy + radius*sin(angle)))
        return points

    def _redraw(self, *_):
        w, h = self.winfo_width(), self.winfo_height()
        if w <= 1 or h <= 1:
            return
        fraction = max(0.0, min(100.0, self._variable.get())) / 100
        key = (w, h, fraction)
        if key == self._last:
            return
        self._last = key
        self.coords(self._track, *self._capsule(w, h))
        if fraction <= 0:
            self.itemconfigure(self._fill, state="hidden")
        else:
            self.coords(self._fill, *self._capsule(w*fraction, h))
            self.itemconfigure(self._fill, state="normal")

    def _cleanup(self, event):
        if event.widget is self:
            self._variable.trace_remove("write", self._trace)


class ZoomPipelineApp(tk.Tk):
    def __init__(self) -> None:
        _enable_windows_dpi_awareness()
        super().__init__()
        self.withdraw()
        self.configure(background="#173D80")
        self.title(f"Zoom to PDF v{app_version.__version__}")
        self.resizable(True, True)

        self.script_dir = get_project_root()
        saved_cfg = settings_store.load_settings()

        self.log_queue: queue.Queue[Tuple[str, str]] = queue.Queue()
        self.worker_thread: Optional[threading.Thread] = None
        self._closing: bool = False
        self.last_pdf_path: Optional[Path] = None
        self._tooltips: list[_OverflowTooltip] = []

        downloads_dir = str(Path.home() / "Downloads")
        init_video_dir = str(saved_cfg.get("video_dir") or downloads_dir)
        init_pdf_dir = str(saved_cfg.get("pdf_dir") or init_video_dir)
        init_local_browse_dir = str(saved_cfg.get("local_browse_dir") or downloads_dir)
        saved_local_file = str(saved_cfg.get("local_file_path") or "").strip()

        if saved_local_file and Path(saved_local_file).expanduser().exists():
            init_local_field = saved_local_file
        elif Path(init_local_browse_dir).expanduser().exists():
            init_local_field = init_local_browse_dir
        else:
            init_local_field = downloads_dir

        saved_slides_file = str(saved_cfg.get("slides_file_path") or "").strip()
        init_slides_field = (
            saved_slides_file
            if (saved_slides_file and Path(saved_slides_file).expanduser().is_file())
            else ""
        )

        init_same_folder = bool(saved_cfg.get("same_folder", True))
        init_local_same_folder = bool(saved_cfg.get("local_same_folder", True))
        init_source_mode = str(saved_cfg.get("source_mode") or "zoom")
        if init_source_mode not in ("zoom", "local"):
            init_source_mode = "zoom"

        def pick_valid(key: str, mapping: Dict[str, object]) -> str:
            val = str(saved_cfg.get(key) or "")
            return val if val in mapping else list(mapping.keys())[0]

        init_method_label = pick_valid("transcription_method", TRANSCRIPTION_METHODS)
        init_model_label = pick_valid("whisper_model", WHISPER_MODELS)
        init_lang_label = pick_valid("lecture_language", LANGUAGE_OPTIONS)
        init_profile_label = pick_valid("gpu_profile", GPU_PROFILES)
        init_video_q_label = pick_valid("video_quality", VIDEO_QUALITY_PROFILES)
        init_audio_q_label = pick_valid("audio_quality", AUDIO_QUALITY_PROFILES)
        init_llm_provider_label = pick_valid("llm_provider", LLM_PROVIDERS)
        init_llm_provider_code = LLM_PROVIDERS[init_llm_provider_label]["code"]
        init_llm_api_key = (
            settings_store.get_api_key(saved_cfg, init_llm_provider_code)
            if init_llm_provider_code not in ("", "none")
            else ""
        )

        saved_cam_mode = str(saved_cfg.get("camera_filter_mode") or "")
        if saved_cam_mode in CAMERA_FILTER_MODES:
            init_cam_mode_label = saved_cam_mode
        else:
            raw_cam_lvl = saved_cfg.get("camera_filter_level", DEFAULT_CAMERA_FILTER_LEVEL)
            init_cam_mode_label = camera_filter_level_to_mode(raw_cam_lvl)  # type: ignore[arg-type]

        self.local_browse_dir: str = init_local_browse_dir
        self._last_whisper_lang_label: str = init_lang_label
        self._base_min_w: int = 720
        self._base_min_h: int = 560
        self._extra_pdf_row_h: int = 30

        self.source_mode_var = tk.StringVar(value=init_source_mode)
        self.url_var = tk.StringVar(value=self._get_initial_clipboard_url())
        self.local_file_var = tk.StringVar(value=init_local_field)
        _saved_lp = Path(saved_local_file).expanduser() if saved_local_file else None
        _init_title = ""
        if _saved_lp is not None and _saved_lp.is_file():
            _init_title = extract_clean_title(_saved_lp.stem, "") or sanitize_filename(_saved_lp.stem)
        self.lecture_name_var = tk.StringVar(value=_init_title)
        self._last_auto_title: str = _init_title
        self.slides_file_var = tk.StringVar(value=init_slides_field)

        self.same_folder_var = tk.BooleanVar(value=init_same_folder)
        self.local_same_folder_var = tk.BooleanVar(value=init_local_same_folder)
        self.video_dir_var = tk.StringVar(value=init_video_dir)
        self.pdf_dir_var = tk.StringVar(value=init_pdf_dir)
        self.local_pdf_dir_var = tk.StringVar(
            value=str(saved_cfg.get("local_pdf_dir") or init_video_dir)
        )

        self.method_var = tk.StringVar(value=init_method_label)
        self.model_var = tk.StringVar(value=init_model_label)
        self.lang_var = tk.StringVar(value=init_lang_label)
        self.profile_var = tk.StringVar(value=init_profile_label)
        self.video_q_var = tk.StringVar(value=init_video_q_label)
        self.audio_q_var = tk.StringVar(value=init_audio_q_label)
        self.llm_provider_var = tk.StringVar(value=init_llm_provider_label)
        self.llm_api_key_var = tk.StringVar(value=init_llm_api_key)
        self._active_key_provider = LLM_PROVIDERS[init_llm_provider_label]["code"]
        self.cam_filter_mode_var = tk.StringVar(value=init_cam_mode_label)
        self.status_var = tk.StringVar(value="Ready.")
        try:
            self._last_update_check_ts: int = int(float(saved_cfg.get("last_update_check_ts", 0) or 0))
        except (TypeError, ValueError):
            self._last_update_check_ts = 0
        self._skipped_update_version: str = str(saved_cfg.get("skipped_update_version") or "").strip()
        self._update_check_in_progress: bool = False

        self._configure_visual_style()
        self._load_app_icon()
        self._build_ui()
        self._attach_overflow_tooltips()
        self._bind_clipboard_shortcuts()
        self.local_file_var.trace_add("write", self._on_local_file_path_edited)
        self._on_source_mode_changed()
        self._on_same_folder_toggled()
        self._on_method_changed()
        self._on_llm_provider_changed()
        self._lock_initial_window_floor()
        self.update_idletasks()
        if getattr(self, "_visual_refresh_job", None) is not None:
            self.after_cancel(self._visual_refresh_job)
        self._flush_visual_refresh()
        self.deiconify()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(120, self._poll_queue)
        self.after(2500, self._schedule_auto_update_check)

    def _get_dpi_scale(self) -> float:
        try:
            return max(1.0, float(self.winfo_fpixels("1i")) / 96.0)
        except Exception:
            return 1.0

    def _get_work_area(self) -> Tuple[int, int, int, int]:
        """Return usable desktop work area (left, top, right, bottom) excluding Windows taskbar."""
        if sys.platform == "win32":
            try:
                class _RECT(ctypes.Structure):
                    _fields_ = [
                        ("left", ctypes.c_long),
                        ("top", ctypes.c_long),
                        ("right", ctypes.c_long),
                        ("bottom", ctypes.c_long),
                    ]

                rect = _RECT()
                if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):  # type: ignore[attr-defined]
                    if rect.right > rect.left and rect.bottom > rect.top:
                        return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
            except Exception:
                pass
        sw = max(800, int(self.winfo_screenwidth()))
        sh = max(600, int(self.winfo_screenheight()))
        return 0, 0, sw, max(500, sh - 44)

    def _lock_initial_window_floor(self) -> None:
        self.update_idletasks()
        self._refresh_card_heights()
        self.update_idletasks()
        left, top, right, bottom = self._get_work_area()
        work_w = max(850, right - left)
        work_h = max(480, bottom - top)
        est_frame_h = int(round(38 * self._get_dpi_scale()))

        self._base_min_w = min(work_w, max(850, self.winfo_reqwidth()))
        req_h = max(480, self.winfo_reqheight())
        init_w = min(work_w, max(960, self._base_min_w))
        init_h = min(max(480, work_h - est_frame_h), req_h)

        cx = left + max(0, (work_w - init_w) // 2)
        cy = top + max(0, (work_h - (init_h + est_frame_h)) // 2)
        self.minsize(self._base_min_w, init_h)
        self.geometry(f"{init_w}x{init_h}+{cx}+{cy}")
        self._last_auto_height: int = init_h
        self._pending_shrink_to_fit: bool = False
        self._layout_ready = True

    def _sync_minsize_for_pdf_row(self, visible: bool, shrink_to_fit: bool = False) -> None:
        # Let Tk settle geometry once; do not recursively flush idle tasks.
        if not getattr(self, "_layout_ready", False):
            return
        if shrink_to_fit:
            self._pending_shrink_to_fit = True
        if getattr(self, "_geometry_job", None) is not None:
            self.after_cancel(self._geometry_job)
        self._geometry_job = self.after_idle(self._measure_panel_layout)

    def _measure_panel_layout(self):
        self._geometry_job = None
        self._refresh_card_heights()
        self._geometry_job = self.after_idle(self._apply_panel_layout)

    def _apply_panel_layout(self):
        self._geometry_job = None
        shrink_to_fit = bool(getattr(self, "_pending_shrink_to_fit", False))
        self._pending_shrink_to_fit = False

        left, top, right, bottom = self._get_work_area()
        work_w = max(850, right - left)
        work_h = max(480, bottom - top)

        frame_top = max(0, self.winfo_rooty() - self.winfo_y())
        if frame_top <= 0:
            frame_top = int(round(31 * self._get_dpi_scale()))
        outer_extra_h = frame_top + 8
        max_client_h = max(480, work_h - outer_extra_h)

        req_h = min(max_client_h, max(480, self.winfo_reqheight()))
        min_w = min(work_w, max(850, self._base_min_w))
        self.minsize(min_w, req_h)

        is_zoomed = False
        try:
            is_zoomed = self.state() == "zoomed"
        except Exception:
            pass

        if not is_zoomed:
            cur_w = max(min_w, self.winfo_width())
            cur_h = self.winfo_height()
            log_open = bool(getattr(self, "_log_frame", None) is not None and self._log_frame.winfo_manager())
            last_auto = getattr(self, "_last_auto_height", cur_h)
            user_stretched = cur_h > last_auto + 24

            if shrink_to_fit or not log_open:
                target_h = req_h
                self._last_auto_height = target_h
            elif user_stretched and cur_h >= req_h:
                target_h = min(max_client_h, cur_h)
            else:
                target_h = req_h
                self._last_auto_height = target_h

            cur_x = self.winfo_x()
            cur_y = self.winfo_y()
            clamped_x = max(left, min(cur_x, max(left, right - cur_w)))
            outer_h = target_h + outer_extra_h

            # Center vertically ONLY if expanding pushes the bottom edge past the visible monitor area
            if cur_y + outer_h > bottom:
                new_y = top + max(0, (work_h - outer_h) // 2)
            else:
                new_y = cur_y

            if target_h != cur_h or new_y != cur_y or clamped_x != cur_x:
                self.geometry(f"{cur_w}x{target_h}+{clamped_x}+{new_y}")

        self._schedule_visual_refresh()

    def _get_camera_filter_level(self) -> int:
        return int(CAMERA_FILTER_MODES.get(self.cam_filter_mode_var.get(), DEFAULT_CAMERA_FILTER_LEVEL))

    def _save_config(self) -> None:
        try:
            cur_local = self.local_file_var.get().strip()
            if cur_local:
                p_local = Path(cur_local).expanduser()
                if p_local.is_file():
                    self.local_browse_dir = str(p_local.resolve().parent)
                elif p_local.is_dir():
                    self.local_browse_dir = str(p_local.resolve())

            lang_to_save = self.lang_var.get()
            if self._get_method_code() == "vtt" and self._last_whisper_lang_label in LANGUAGE_OPTIONS:
                lang_to_save = self._last_whisper_lang_label

            payload = {
                "source_mode": self.source_mode_var.get(),
                "transcription_method": self.method_var.get(),
                "whisper_model": self.model_var.get(),
                "lecture_language": lang_to_save,
                "gpu_profile": self.profile_var.get(),
                "video_quality": self.video_q_var.get(),
                "audio_quality": self.audio_q_var.get(),
                "camera_filter_mode": self.cam_filter_mode_var.get(),
                "camera_filter_level": self._get_camera_filter_level(),
                "same_folder": bool(self.same_folder_var.get()),
                "local_same_folder": bool(self.local_same_folder_var.get()),
                "video_dir": self.video_dir_var.get().strip(),
                "pdf_dir": self.pdf_dir_var.get().strip(),
                "local_pdf_dir": self.local_pdf_dir_var.get().strip(),
                "local_browse_dir": self.local_browse_dir,
                "local_file_path": cur_local,
                "slides_file_path": self.slides_file_var.get().strip(),
                "llm_provider": self.llm_provider_var.get(),
                "last_update_check_ts": int(self._last_update_check_ts),
                "skipped_update_version": self._skipped_update_version,
            }
            if self._active_key_provider not in ("", "none"):
                settings_store.set_api_key(payload, self._active_key_provider, self.llm_api_key_var.get())
            settings_store.save_settings(payload)
        except Exception:
            pass

    def _on_close(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            confirmed = messagebox.askyesno(
                "Transcription in Progress",
                "Transcription is still running.\n\nStop the current process and exit?",
                icon="warning",
                parent=self,
            )
            if not confirmed:
                return
            self._closing = True
            runner.terminate_active_process()
        self._save_config()
        self._closing = True
        job = getattr(self, "_visual_refresh_job", None)
        if job is not None:
            self.after_cancel(job)
        job = getattr(self, "_advanced_reveal_job", None)
        if job is not None:
            self.after_cancel(job)
            self._advanced_reveal_job = None
        self.destroy()

    def _get_initial_clipboard_url(self) -> str:
        try:
            clip = self.clipboard_get().strip()
            if clip.startswith("http") and "zoom.us" in clip:
                return clip
        except tk.TclError:
            pass
        return ""

    def _attach_overflow_tooltips(self) -> None:
        """Attach hover tooltips for overflowing text in Entries, Comboboxes (closed & open), and Status."""
        pairs = [
            (self.url_entry, self.url_var),
            (self.local_file_entry, self.local_file_var),
            (self.name_entry, self.lecture_name_var),
            (self.slides_entry, self.slides_file_var),
            (self.video_dir_entry, None),
            (self.pdf_dir_entry, self.pdf_dir_var),
            (self.method_combo, self.method_var),
            (self.profile_combo, self.profile_var),
            (self.model_combo, self.model_var),
            (self.lang_combo, self.lang_var),
            (self.llm_combo, self.llm_provider_var),
            (self.llm_key_entry, None),
            (self.video_q_combo, self.video_q_var),
            (self.audio_q_combo, self.audio_q_var),
            (self.cam_filter_combo, self.cam_filter_mode_var),
            (self.status_lbl, self.status_var),
        ]
        for widget, var in pairs:
            self._tooltips.append(_OverflowTooltip(widget, text_var=var, always_show=widget is self.status_lbl))
            if isinstance(widget, ttk.Combobox):
                widget.configure(exportselection=False)
                def clear_combo_selection(_event=None, combo=widget):
                    # Tk selects all text after choosing a list item. Clear only
                    # the visual selection, never the stored value.
                    def clear():
                        if combo.winfo_exists():
                            combo.selection_clear()
                            combo.xview_moveto(0)
                    combo.after_idle(clear)
                widget.bind("<<ComboboxSelected>>", clear_combo_selection, add="+")
                widget.bind("<FocusOut>", clear_combo_selection, add="+")
                widget.bind("<FocusIn>", clear_combo_selection, add="+")
                widget.bind("<ButtonRelease-1>", clear_combo_selection, add="+")


        self._get_key_tooltip = _OverflowTooltip(self.get_llm_key_btn, static_text="")
        self._tooltips.append(self._get_key_tooltip)
        self._tooltips.append(
            _OverflowTooltip(self.about_btn, static_text="About Zoom to PDF")
        )

    def _bind_clipboard_shortcuts(self) -> None:
        def on_ctrl_key(event: tk.Event) -> Optional[str]:
            if not (event.state & 0x4):
                return None
            widget = event.widget
            kc = getattr(event, "keycode", 0)
            if isinstance(widget, (ttk.Entry, tk.Entry)):
                if str(widget.cget("state")) == str(tk.DISABLED):
                    return None
                if kc == 86:
                    self._paste_into_entry(widget)
                    return "break"
                if kc == 67:
                    widget.event_generate("<<Copy>>")
                    return "break"
                if kc == 88:
                    widget.event_generate("<<Cut>>")
                    return "break"
                if kc == 65:
                    widget.selection_range(0, tk.END)
                    widget.icursor(tk.END)
                    return "break"
            elif isinstance(widget, tk.Text):
                if kc == 67:
                    self._copy_log_selection()
                    return "break"
                if kc == 65:
                    widget.tag_add(tk.SEL, "1.0", tk.END)
                    return "break"
            return None

        self.bind_all("<Control-KeyPress>", on_ctrl_key)

        for entry_w in (
            self.url_entry,
            self.local_file_entry,
            self.name_entry,
            self.slides_entry,
            self.llm_key_entry,
            self.video_dir_entry,
            self.pdf_dir_entry,
        ):
            self._attach_entry_context_menu(entry_w)

        self._attach_log_context_menu(self.log_text)

    def _paste_into_entry(self, entry_widget: tk.Widget) -> None:
        if str(entry_widget.cget("state")) == str(tk.DISABLED):
            return
        try:
            clip = self.clipboard_get().strip()
        except tk.TclError:
            return
        if not clip:
            return
        try:
            if entry_widget.selection_present():  # type: ignore[attr-defined]
                entry_widget.delete(tk.SEL_FIRST, tk.SEL_LAST)  # type: ignore[attr-defined]
        except Exception:
            pass
        entry_widget.insert(tk.INSERT, clip)  # type: ignore[attr-defined]

    def _attach_entry_context_menu(self, entry_widget: tk.Widget) -> None:
        menu = tk.Menu(self, tearoff=0)
        menu.add_command(label="Paste", command=lambda w=entry_widget: self._paste_into_entry(w))
        menu.add_command(label="Copy", command=lambda w=entry_widget: w.event_generate("<<Copy>>"))
        menu.add_command(label="Cut", command=lambda w=entry_widget: w.event_generate("<<Cut>>"))
        menu.add_separator()
        menu.add_command(
            label="Clear",
            command=lambda w=entry_widget: (
                w.delete(0, tk.END) if str(w.cget("state")) != str(tk.DISABLED) else None  # type: ignore[attr-defined]
            ),
        )

        def show_menu(event: tk.Event) -> None:
            entry_widget.focus_set()
            try:
                menu.tk_popup(event.x_root, event.y_root)
            finally:
                menu.grab_release()

        entry_widget.bind("<Button-3>", show_menu)

    def _copy_log_selection(self) -> None:
        try:
            if self.log_text.tag_ranges(tk.SEL):
                txt = self.log_text.get(tk.SEL_FIRST, tk.SEL_LAST)
            else:
                txt = self.log_text.get("1.0", tk.END).strip()
            if txt:
                self.clipboard_clear()
                self.clipboard_append(txt)
        except tk.TclError:
            pass

    def _copy_full_log(self) -> None:
        try:
            txt = self.log_text.get("1.0", tk.END).strip()
            if txt:
                self.clipboard_clear()
                self.clipboard_append(txt)
        except tk.TclError:
            pass

    def _attach_log_context_menu(self, text_widget: tk.Text) -> None:
        menu = tk.Menu(self, tearoff=0)
        menu.add_command(label="Copy Selected", command=self._copy_log_selection)
        menu.add_command(label="Copy Full Log", command=self._copy_full_log)

        def show_menu(event: tk.Event) -> None:
            text_widget.focus_set()
            try:
                menu.tk_popup(event.x_root, event.y_root)
            finally:
                menu.grab_release()

        text_widget.bind("<Button-3>", show_menu)

    def _configure_visual_style(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        self.option_add("*Font", ("Segoe UI", 10))
        style.configure(".", font=("Segoe UI", 10), background="#FFFFFF", foreground="#172B4D")
        style.configure("TFrame", background="#FFFFFF")
        style.configure("TLabel", background="#FFFFFF")
        style.configure("TLabelframe", background="#FFFFFF", borderwidth=0, relief="flat")
        style.configure("TLabelframe.Label", background="#FFFFFF", foreground="#173D80",
                        font=("Segoe UI", 11, "bold"))
        style.configure("TButton", padding=(9, 0), background="#EAF2FF", foreground="#174A99", borderwidth=0)
        style.map("TButton", background=[("active", "#D3E5FF")], foreground=[("disabled", "#8995A5")])
        style.configure("Primary.TButton", background="#1769E8", foreground="white", font=("Segoe UI", 13, "bold"), padding=(20,6))
        style.map("Primary.TButton", background=[("disabled", "#9DB5D5"), ("active", "#0955CC")])
        style.configure("Output.TButton", background="#DCEAFF", foreground="#1344AA", font=("Segoe UI", 10, "bold"), padding=(14,5))
        style.map("Output.TButton", background=[("active", "#BFD7FF")])
        style.layout("Segment.TRadiobutton", [("Radiobutton.padding", {"sticky":"nswe", "children":[("Radiobutton.label", {"sticky":"nswe"})]})])
        style.configure("Segment.TRadiobutton", background="#EAF2FF", foreground="#173D80", padding=(14,1), font=("Segoe UI",10,"bold"))
        style.map("Segment.TRadiobutton", background=[("selected","#1557DF"),("active","#D3E5FF")], foreground=[("selected","white"),("disabled","#A2ADBD")])
        style.configure("TEntry", fieldbackground="#F5F8FC", padding=2)
        style.configure("TCombobox", fieldbackground="#F5F8FC", padding=2)
        self._rounded_styles(style)
        # Native scrollbar behaviour with cached, rounded, arrowless artwork.
        images=[]
        for color in ("#A8BAD4", "#7998C2", "#527BB5"):
            im=Image.new("RGBA",(30,60),"#F5F8FC")
            ImageDraw.Draw(im).rounded_rectangle((5,2,24,57),radius=10,fill=color)
            images.append(ImageTk.PhotoImage(im.resize((10,20),Image.Resampling.LANCZOS),master=self))
        track=ImageTk.PhotoImage(Image.new("RGB",(10,20),"#F5F8FC"),master=self)
        self._style_images.extend([track,*images])
        style.element_create("LogScrollbar.trough","image",track,sticky="nsew")
        style.element_create("LogScrollbar.thumb","image",images[0],("pressed",images[2]),("active",images[1]),border=(0,5,0,5),sticky="nsew")
        style.layout("Log.Vertical.TScrollbar",[("LogScrollbar.trough",{"sticky":"ns","children":[("LogScrollbar.thumb",{"expand":1,"sticky":"ns"})]})])

    def _rounded_styles(self, style):
        self._style_images = []
        def element(name, colors, radius=7, size=(36, 24), border=1):
            imgs=[]
            for fill, outline in colors:
                w,h=size; im=Image.new("RGBA",(w*3,h*3),"white"); d=ImageDraw.Draw(im)
                d.rounded_rectangle((1,1,w*3-2,h*3-2),radius=radius*3,fill=fill,outline=outline,width=border*3)
                imgs.append(ImageTk.PhotoImage(im.resize(size,Image.Resampling.LANCZOS),master=self))
            self._style_images.extend(imgs)
            style.element_create(name,"image",imgs[0],("disabled",imgs[3]),("pressed",imgs[2]),("active",imgs[1]),border=radius+1,sticky="nsew")
        for name, palette in {
            "TButton":[("#E8F0FF","#E8F0FF"),("#D5E5FF","#D5E5FF"),("#C5D8F8","#C5D8F8"),("#F0F3F9","#F0F3F9")],
            "Primary.TButton":[("#0955E8","#0955E8"),("#0347CB","#0347CB"),("#073BAE","#073BAE"),("#9DB5D5","#9DB5D5")],
            "Output.TButton":[("#DCEAFF","#8BB5FF"),("#C9DFFF","#669EFF"),("#BBD4FF","#669EFF"),("#EEF2F9","#CCD8E8")],
        }.items():
            en="Round."+name; element(en,palette,size=(36,24) if name=="Primary.TButton" else (36,20))
            # The image owns the fill; the native widget surface must not fill its corners.
            style.configure(name, background="white")
            style.map(name, background=[("disabled","white"),("pressed","white"),("active","white"),("!disabled","white")],
                      foreground=[("disabled","#61748D" if name!="Primary.TButton" else "#FFFFFF"),("!disabled","white" if name=="Primary.TButton" else "#174A99")])
            style.layout(name,[(en,{"sticky":"nsew","children":[("Button.padding",{"sticky":"nsew","children":[("Button.label",{"sticky":"nsew"})]})]})])
        style.layout("LegacyPrimary.TButton", style.layout("Primary.TButton"))
        style.configure("LegacyPrimary.TButton", font=("Segoe UI", 13, "bold"), padding=(20,6))
        # Native state handling, but custom artwork for the play and checkbox indicators.
        # Use the native compound label to center the icon and text as one unit.
        # The extra transparent width provides a consistent gap on both states.
        self._primary_play_images = []
        for filename in ("play.png", "play_disabled.png"):
            self._primary_play_images.append(ImageTk.PhotoImage(self._asset_image("icons/" + filename), master=self))
        self._style_images.extend(self._primary_play_images)
        style.configure("Primary.TButton", font=("Georgia", 16, "bold"), padding=(0, 0), anchor="center")
        check_images = []
        for checked, disabled, active in ((False,False,False),(True,False,False),
                (False,True,False),(True,True,False),(False,False,True),(True,False,True)):
            im = Image.new("RGB", (64, 64), "white")
            d = ImageDraw.Draw(im)
            outline = "#B9C7DA" if disabled else "#1769E8" if active or checked else "#829FC7"
            fill = ("#9DB5D5" if disabled else "#0955E8") if checked else ("#F0F3F8" if disabled else "white")
            d.rounded_rectangle((5,5,58,58), radius=13, fill=fill, outline=outline, width=4)
            if checked:
                d.line([(16,32),(27,43),(47,20)], fill="white", width=6, joint="curve")
            indicator = Image.new("RGB", (25, 20), "white")
            indicator.paste(im.resize((20,20), Image.Resampling.LANCZOS), (0,0))
            check_images.append(ImageTk.PhotoImage(indicator, master=self))
        self._style_images.extend(check_images)
        style.element_create("ModernCheck.indicator", "image", check_images[0],
            ("disabled","selected",check_images[3]), ("disabled",check_images[2]),
            ("active","selected",check_images[5]), ("selected",check_images[1]),
            ("active",check_images[4]), sticky="")
        style.layout("Modern.TCheckbutton", [("Checkbutton.padding", {"sticky":"nsew", "children":[
            ("ModernCheck.indicator", {"side":"left", "sticky":""}),
            ("Checkbutton.label", {"side":"left", "sticky":"nsew"})]})])
        style.configure("Modern.TCheckbutton", background="white", foreground="#172B4D", padding=0)
        style.map("Modern.TCheckbutton", background=[("disabled","white"),("active","white"),("!disabled","white")],
                  foreground=[("disabled","#8995A5"),("!disabled","#172B4D")])
        element("Round.Entry",[("white","#BACAE3"),("white","#8BB5FF"),("white","#659AFF"),("#F0F3F8","#D2DCEB")],radius=6,size=(36,20))
        style.layout("TEntry",[("Round.Entry",{"sticky":"nsew","children":[("Entry.padding",{"sticky":"nsew","children":[("Entry.textarea",{"sticky":"nsew"})]})]})])
        style.configure("TEntry",padding=(8,0),fieldbackground="white")
        # Keep the native combobox text area and dropdown bindings; only replace
        # the field artwork and arrow. Explicit selection colors prevent the
        # readonly value from becoming invisible when focus returns from the list.
        arrows = []
        for filename in ("chevron.png", "chevron_active.png", "chevron_disabled.png"):
            im = self._asset_image("icons/" + filename)
            arrows.append(ImageTk.PhotoImage(im.resize((24,18), Image.Resampling.LANCZOS), master=self))
        self._style_images.extend(arrows)
        style.element_create("ModernCombo.downarrow", "image", arrows[0],
                             ("disabled", arrows[2]), ("active", arrows[1]), sticky="")
        style.layout("TCombobox", [("Round.Entry", {"sticky": "nsew", "children": [
            ("ModernCombo.downarrow", {"side": "right", "sticky": ""}),
            ("Combobox.padding", {"sticky": "nsew", "children": [
                ("Combobox.textarea", {"sticky": "nsew"})]})]})])
        style.configure("TCombobox", padding=(8, 0), fieldbackground="white",
                        foreground="#172B4D", selectbackground="white",
                        selectforeground="#172B4D")
        style.map("TCombobox",
                  fieldbackground=[("disabled", "#F0F3F8"), ("!disabled", "white")],
                  foreground=[("disabled", "#8995A5"), ("!disabled", "#172B4D")],
                  selectbackground=[("disabled", "#F0F3F8"), ("!disabled", "white")],
                  selectforeground=[("disabled", "#8995A5"), ("!disabled", "#172B4D")])
        # Two joined halves, with a rounded outer track and rounded blue selection.
        for side in ("Left", "Right"):
            pics=[]
            for color, selected, disabled in (("#E8F0FF",False,False),("#D5E5FF",False,False),("#0955E8",True,False),("#EEF2F8",False,True),("#B9CDEB",True,True)):
                im=Image.new("RGB",(108,72),"white"); d=ImageDraw.Draw(im)
                track="#EEF2F8" if disabled else "#E8F0FF"
                bounds=(1,1,126,70) if side=="Left" else (-18,1,106,70)
                d.rounded_rectangle(bounds,radius=21,fill=track)
                if selected:
                    d.rounded_rectangle((1 if side=="Left" else 0,1,107 if side=="Left" else 106,70),radius=21,fill=color)
                elif color!=track:
                    d.rounded_rectangle(bounds,radius=21,fill=color)
                pics.append(ImageTk.PhotoImage(im.resize((36,24),Image.Resampling.LANCZOS),master=self))
            self._style_images.extend(pics)
            en="Round.Segment"+side
            style.element_create(en,"image",pics[0],("disabled","selected",pics[4]),("disabled",pics[3]),("selected",pics[2]),("active",pics[1]),border=8,sticky="nsew")
            name=side+".Segment.TRadiobutton"
            style.layout(name,[(en,{"sticky":"nsew","children":[("Radiobutton.padding",{"sticky":"nsew","children":[("Radiobutton.label",{"sticky":"nsew"})]})]})])
            style.configure(name,background="white",padding=(14,0),font=("Segoe UI",10,"bold"))
            style.map(name,background=[("!disabled","white"),("disabled","white")],foreground=[("disabled","selected","#FFFFFF"),("disabled","#687A92"),("selected","white"),("!selected","#173D80")])
        style.layout("Utility.TButton",style.layout("TButton"))
        style.configure("Utility.TButton",font=("Segoe UI Semibold",10),padding=(5,0))
        style.configure("Link.TButton",padding=(8,1),foreground="#0955E8",font=("Segoe UI Semibold",10))
        style.layout("CompactUtility.TButton",style.layout("TButton"))
        style.configure("CompactUtility.TButton",font=("Segoe UI Semibold",10),padding=(3,0),width=0)
        style.layout("Link.TButton",style.layout("TButton"))

    def _load_app_icon(self) -> None:
        root = get_resource_root() / "assets"
        try:
            self.iconbitmap(str(root / "app_icon.ico"))
        except (tk.TclError, OSError):
            pass
        self._brand_icon = None
        try:
            with Image.open(root / "app_icon_master.png") as image:
                self._brand_icon = ImageTk.PhotoImage(image.convert("RGBA").resize((44, 44), Image.Resampling.LANCZOS), master=self)
            self.iconphoto(True, self._brand_icon)
        except (OSError, tk.TclError):
            pass

    def _schedule_visual_refresh(self, event=None, delay_ms: int = 0):
        # Coalesce live resize bursts with a short debounce so Windows DWM never
        # shows black rectangles while dragging; programmatic updates paint immediately.
        prev = getattr(self, "_visual_refresh_job", None)
        if prev is not None:
            try:
                self.after_cancel(prev)
            except Exception:
                pass
            self._visual_refresh_job = None
        effective_delay = delay_ms if delay_ms > 0 else (55 if event is not None else 0)
        if effective_delay > 0:
            self._visual_refresh_job = self.after(effective_delay, self._flush_visual_refresh)
        else:
            self._visual_refresh_job = self.after_idle(self._flush_visual_refresh)

    def _flush_visual_refresh(self):
        self._visual_refresh_job = None
        if self._closing:
            return
        self._paint_gradient()
        for _, _, _, redraw, sync_geometry in self._cards:
            sync_geometry()
            redraw()
        self._redraw_header()

    def _paint_gradient(self, event=None) -> None:
        # One screen-sized backing image; panel height changes only expose more of it.
        w=max(self.winfo_screenwidth(),self.winfo_width(),960)
        h=max(self.winfo_screenheight(),self.winfo_height(),720)
        if hasattr(self,"_gradient_pil"):
            old_w,old_h=self._gradient_pil.size
            if w<=old_w and h<=old_h:
                return
            w,h=max(w,old_w),max(h,old_h)
        if not hasattr(self,"_gradient_master"):
            self._gradient_master = self._asset_image("background.png").convert("RGB")
        self._gradient_pil=(self._gradient_master if self._gradient_master.size == (w,h) else self._gradient_master.resize((w,h),Image.Resampling.LANCZOS))
        self._gradient_photo=ImageTk.PhotoImage(self._gradient_pil,master=self)
        self._background.itemconfigure(self._gradient_item,image=self._gradient_photo)
        self._gradient_size=(w,h)

    def _toggle_advanced(self) -> None:
        # The settings frame stays gridded inside its own container. Only
        # the container is mapped/unmapped; its children are never moved
        # off screen or re-positioned individually.
        job = self._advanced_reveal_job
        if job is not None:
            self.after_cancel(job)
            self._advanced_reveal_job = None
        slot = self._advanced_slot
        if slot.winfo_manager():
            focused = self.focus_get()
            if focused is not None and str(focused).startswith(str(self._advanced) + "."):
                self._advanced_btn.focus_set()
            slot.grid_remove()
            self._advanced_cover.place_forget()
            self._advanced_btn.configure(text="Advanced Settings  ▾")
        else:
            # A lightweight sibling covers the controls while Tk and the
            # window manager settle the geometry. No native redraw locks.
            self._advanced_cover.place(x=0, y=0, relwidth=1, relheight=1)
            self._advanced_cover.lift()
            slot.grid()
            self._advanced_btn.configure(text="Advanced Settings  ▴")
            self._advanced_reveal_job = self.after_idle(
                lambda: self._reveal_advanced(0, None))
        self._sync_minsize_for_pdf_row(False)

    def _reveal_advanced(self, attempt: int, previous) -> None:
        self._advanced_reveal_job = None
        slot = self._advanced_slot
        if self._closing or not slot.winfo_manager():
            return
        canvas = slot.master.master
        geometry = (slot.winfo_width(), slot.winfo_height(),
                    slot.winfo_rooty(), canvas.winfo_height(),
                    self.winfo_height())
        bottom = geometry[2] + geometry[1]
        ready = (slot.winfo_ismapped() and geometry[0] > 1
                 and geometry[1] >= self._advanced.winfo_reqheight()
                 and bottom <= canvas.winfo_rooty() + geometry[3]
                 and bottom <= self.winfo_rooty() + geometry[4]
                 and getattr(self, "_geometry_job", None) is None)
        if (not ready or geometry != previous) and attempt < 12:
            self._advanced_reveal_job = self.after(
                12, lambda: self._reveal_advanced(attempt + 1, geometry))
            return
        self._advanced_cover.place_forget()

    def _asset_image(self, relative_path):
        with Image.open(get_resource_root() / "assets" / relative_path) as image:
            return image.copy()

    def _section_icon(self, name, size=34):
        filename = {"slides": "slides", "pdf": "pdf_output", "settings": "processing", "play": "play_probe"}[name]
        im = self._asset_image("icons/" + filename + ".png")
        if name == "play":
            im = im.resize((size, size), Image.Resampling.LANCZOS)
        else:
            im.thumbnail((size, size), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(im, master=self)
        self._ui_images.append(photo)
        return photo

    def _card(self, row, column=0, span=2, padx=(0,0), inset=(9,6), bottom=9, expand_y: bool = False):
        # The canvas provides genuine rounded corners; the interior holds native widgets.
        c=tk.Canvas(self._body, highlightthickness=0, bd=0, background="white")
        c.grid(row=row+1,column=column,columnspan=span,sticky="nsew",padx=(18 if column==0 else padx[0],18 if column+span==2 else padx[1]),pady=(0,bottom))
        ix,iy=inset
        f=ttk.Frame(c,padding=(4,0)); item=c.create_window(ix,iy,anchor="nw",window=f)
        # Rounded native Canvas shape plus four tiny antialiased corner patches.
        outline=c.create_polygon(0,0,1,0,1,1,0,1,fill="white",outline="#BFD3F5",smooth=False)
        c.tag_lower(outline)
        corners=[c.create_image(0,0,anchor="nw") for _ in range(4)]
        for corner in corners: c.tag_raise(corner,outline)
        last_key=None; last_width=None; last_inner_h=None
        r=14
        def _sync_inner_height():
            nonlocal last_inner_h
            if not expand_y:
                return
            log_open = bool(getattr(self, "_log_frame", None) is not None and self._log_frame.winfo_manager())
            if log_open:
                req_inner = max(1, f.winfo_reqheight())
                avail = max(req_inner, c.winfo_height() - 2*iy)
                if avail != last_inner_h:
                    last_inner_h = avail
                    c.itemconfigure(item, height=avail)
            else:
                if last_inner_h != 0:
                    last_inner_h = 0
                    c.itemconfigure(item, height=0)
        def sync_geometry():
            nonlocal last_width
            w = c.winfo_width()
            if w > 2 * ix:
                width = max(1, w - 2 * ix)
                if width != last_width:
                    last_width = width
                    c.itemconfigure(item, width=width)
            _sync_inner_height()
        def measure(event=None):
            _sync_inner_height()
            h=f.winfo_reqheight()+2*iy
            if int(c.cget("height")) != h:
                c.configure(height=h)
                self._schedule_visual_refresh()
        def on_resize(event=None):
            w, h = c.winfo_width(), c.winfo_height()
            if w>=25 and h>=25:
                # Track only the white card rect and existing corners during live drag;
                # defer heavy ttk child relayout & PIL corner compositing until drag pauses.
                c.coords(outline,0,0,w-1,0,w-1,h-1,0,h-1)
                for idx,(cx,cy) in enumerate(((0,0),(w-r,0),(0,h-r),(w-r,h-r))):
                    c.coords(corners[idx],cx,cy)
            self._schedule_visual_refresh(event=event, delay_ms=55)
        def redraw(event=None):
            nonlocal last_key
            w,h=c.winfo_width(),c.winfo_height()
            if w<25 or h<25 or not hasattr(self,"_gradient_pil"): return
            x,y=c.winfo_x(),c.winfo_y()
            key=(w,h,x,y,self._gradient_size)
            if key==last_key: return
            c.coords(outline,0,0,w-1,0,w-1,h-1,0,h-1)
            if not hasattr(self,"_corner_templates"):
                im=Image.new("RGBA",(r*4,r*4)); d=ImageDraw.Draw(im)
                d.rounded_rectangle((1,1,r*4-2,r*4-2),radius=r*2,fill="white",outline="#BFD3F5",width=2)
                im=im.resize((r*2,r*2),Image.Resampling.LANCZOS)
                self._corner_templates=[im.crop((a,b,a+r,b+r)) for a,b in ((0,0),(r,0),(0,r),(r,r))]
            photos=[]
            for idx,(cx,cy) in enumerate(((0,0),(w-r,0),(0,h-r),(w-r,h-r))):
                patch=self._gradient_pil.crop((x+cx,y+cy,x+cx+r,y+cy+r)).convert("RGBA")
                patch.alpha_composite(self._corner_templates[idx])
                photo=ImageTk.PhotoImage(patch,master=self); photos.append(photo)
                c.coords(corners[idx],cx,cy); c.itemconfigure(corners[idx],image=photo)
            c._corner_photos=photos
            last_key=key
        c.bind("<Configure>",on_resize); f.bind("<Configure>",measure)
        self._cards.append((c,f,measure,redraw,sync_geometry))
        f.columnconfigure(0,weight=1)
        return f

    def _heading(self, parent, title, subtitle="", icon=None):
        top=ttk.Frame(parent); top.grid(row=0,column=0,columnspan=5,sticky="ew",pady=(0,2))
        if icon: ttk.Label(top,image=self._section_icon(icon)).pack(side=tk.LEFT,anchor="n",padx=(0,10))
        labels=ttk.Frame(top); labels.pack(side=tk.LEFT,fill=tk.X,expand=True)
        ttk.Label(labels,text=title,font=("Segoe UI",13,"bold"),foreground="#102B68").pack(anchor="w")
        if subtitle: ttk.Label(labels,text=subtitle,foreground="#526688",font=("Segoe UI",9)).pack(anchor="w")
        return top

    def _refresh_card_heights(self):
        for _,_,measure,_,_ in self._cards: measure()
        self._schedule_visual_refresh()

    def _toggle_log(self):
        collapsing = bool(self._log_frame.winfo_manager())
        if collapsing:
            self._log_frame.grid_remove()
            self._log_btn.configure(text="▾  Show Log")
            self._body.rowconfigure(5, weight=0)
            self._body.rowconfigure(6, weight=1)
        else:
            self._log_frame.grid()
            self._log_btn.configure(text="▴  Hide Log")
            self._body.rowconfigure(5, weight=1)
            self._body.rowconfigure(6, weight=0)
        self._sync_minsize_for_pdf_row(False, shrink_to_fit=collapsing)

    def _build_ui(self) -> None:
        self._ui_images=[]; self._cards=[]
        self._background = tk.Canvas(self, highlightthickness=0, background="#173D80")
        self._background.place(relwidth=1, relheight=1)
        self._gradient_item = self._background.create_image(0,0,anchor="nw")
        def _on_bg_configure(event):
            if hasattr(self, "_gradient_size"):
                gw, gh = self._gradient_size
                if event.width <= gw and event.height <= gh:
                    return
            self._schedule_visual_refresh(event=event, delay_ms=55)
        self._background.bind("<Configure>", _on_bg_configure)
        header=tk.Canvas(self,highlightthickness=0,bd=0,height=86,bg="#102B68")
        header.grid(row=0,column=0,columnspan=2,sticky="ew",padx=18,pady=(5,5))
        self._header_canvas=header
        try:
            with Image.open(get_resource_root()/"assets"/"app_icon_master.png") as im:
                self._header_icon=ImageTk.PhotoImage(im.convert("RGBA").resize((78,78),Image.Resampling.LANCZOS),master=self)
            header.create_image(14,43,image=self._header_icon,anchor="w")
        except (OSError,tk.TclError): pass
        header.create_text(110,28,text="Zoom to PDF",font=("Georgia",30,"bold"),fill="white",anchor="w")
        header.create_text(112,65,text="Turn your lectures into structured PDF",font=("Segoe UI",12),fill="#E3EDFF",anchor="w")
        # Translucent About button, composited against the actual header background.
        about_font = tkfont.Font(root=self, family="Segoe UI Semibold", size=10)
        about_w = max(102, about_font.measure("About") + 54)
        about_h = max(32, about_font.metrics("linespace") + 12)
        self.about_btn=tk.Canvas(header,width=about_w,height=about_h,highlightthickness=0,bd=0,takefocus=True,bg="#173D80",cursor="hand2")
        self._about_surface=self.about_btn.create_image(0,0,anchor="nw")
        self._about_faces={}
        self._about_hover=False
        self._about_pressed=False
        icon_x=17; icon_y=about_h/2
        # Supersampled outline information glyph, consistent with the action icons.
        glyph_size = 22
        glyph = self._asset_image("icons/about.png")
        self._about_info_icon = ImageTk.PhotoImage(glyph.resize((glyph_size, glyph_size), Image.Resampling.LANCZOS), master=self)
        self.about_btn.create_image(icon_x, icon_y, image=self._about_info_icon)
        self.about_btn.create_text(32,icon_y,text="About",anchor="w",font=about_font,fill="white")
        self._about_font=about_font
        def refresh_about():
            state="pressed" if self._about_pressed else "hover" if self._about_hover or self.focus_get()==self.about_btn else "normal"
            face=self._about_faces.get(state)
            if face is not None:
                self.about_btn.itemconfigure(self._about_surface,image=face)
        def about_enter(_event):
            self._about_hover=True; refresh_about()
        def about_leave(_event):
            self._about_hover=False; self._about_pressed=False; refresh_about()
        def about_press(_event):
            self.about_btn.focus_set(); self._about_pressed=True; refresh_about()
        def about_release(event):
            invoke=self._about_pressed and 0<=event.x<about_w and 0<=event.y<about_h
            self._about_pressed=False; refresh_about()
            if invoke: self._show_about_dialog()
        self.about_btn.bind("<Enter>",about_enter)
        self.about_btn.bind("<Leave>",about_leave)
        self.about_btn.bind("<Button-1>",about_press)
        self.about_btn.bind("<ButtonRelease-1>",about_release)
        self.about_btn.bind("<FocusIn>",lambda e:refresh_about())
        self.about_btn.bind("<FocusOut>",lambda e:refresh_about())
        self.about_btn.bind("<Return>",lambda e:self._show_about_dialog())
        self.about_btn.bind("<space>",lambda e:self._show_about_dialog())
        self._about_item=header.create_window(0,43,window=self.about_btn,anchor="e")
        self._header_bg_item=header.create_image(0,0,anchor="nw",tags="gradient")
        header.tag_lower(self._header_bg_item)
        about_overlays={}
        for name, opacity, outline in (("normal",32,128),("hover",58,195),("pressed",82,230)):
            scale=4
            overlay=Image.new("RGBA",(about_w*scale,about_h*scale))
            draw=ImageDraw.Draw(overlay)
            draw.rounded_rectangle((scale,scale,(about_w-1)*scale-1,(about_h-1)*scale-1),radius=8*scale,fill=(255,255,255,opacity),outline=(255,255,255,outline),width=scale)
            about_overlays[name]=overlay.resize((about_w,about_h),Image.Resampling.LANCZOS)
        header_strip_key = None
        header_about_key = None
        def redraw_header(event=None):
            nonlocal header_strip_key, header_about_key
            w,h=header.winfo_width(),header.winfo_height()
            if w<2 or not hasattr(self,"_gradient_pil"): return
            x,y=header.winfo_x(),header.winfo_y()
            grad_w, grad_h = self._gradient_pil.size
            strip_key=(x,y,h,self._gradient_size)
            if strip_key != header_strip_key:
                header_strip_key = strip_key
                strip_right = min(grad_w, max(x + w, grad_w))
                strip_bottom = min(grad_h, y + h)
                bg_strip = self._gradient_pil.crop((x, y, strip_right, strip_bottom))
                self._header_bg = ImageTk.PhotoImage(bg_strip, master=self)
                header.itemconfigure(self._header_bg_item, image=self._header_bg)
            about_key=(x,y,w,h,self._gradient_size)
            if about_key != header_about_key:
                header_about_key = about_key
                header.coords(self._about_item,w-14,h//2)
                left=max(0,w-14-about_w); top=max(0,h//2-about_h//2)
                patch=self._gradient_pil.crop((x+left,y+top,x+left+about_w,y+top+about_h)).convert("RGBA")
                self._about_faces={
                    name: ImageTk.PhotoImage(Image.alpha_composite(patch,layer),master=self)
                    for name, layer in about_overlays.items()
                }
                refresh_about()
        def on_header_configure(event):
            header.coords(self._about_item,max(about_w+14,event.width-14),max(1,event.height)//2)
            self._schedule_visual_refresh(event=event, delay_ms=55)
        self._redraw_header=redraw_header; header.bind("<Configure>",on_header_configure)
        # Grid cards directly over the gradient; no opaque parent panel.
        self._body=self
        # Root uses pack for header and canvas windows in a dedicated transparent-looking container.
        self._body=self
        self._body.columnconfigure(0,weight=1,uniform="cards"); self._body.columnconfigure(1,weight=1,uniform="cards")
        src_group=self._card(0); top=self._heading(src_group,"1. Recording source","Paste a Zoom recording link or choose a local video file")
        mode_row=ttk.Frame(top); mode_row.pack(side=tk.RIGHT)
        # External monochrome alpha masks; tint per widget state.
        def icon_photo(name, color, size):
            filename = {"link": "zoom_link", "video": "local_video", "folder": "browse", "output": "open_folder"}.get(name, name)
            alpha = self._asset_image("icons/" + filename + ".png").convert("L")
            alpha.thumbnail((size[0]-2, size[1]-2), Image.Resampling.LANCZOS)
            mask = Image.new("L", size)
            mask.paste(alpha, ((size[0]-alpha.width)//2, (size[1]-alpha.height)//2))
            icon = Image.new("RGBA", size, color)
            icon.putalpha(mask)
            photo = ImageTk.PhotoImage(icon, master=self)
            self._ui_images.append(photo)
            return photo
        def source_images(name):
            normal, selected, disabled, disabled_selected = [icon_photo(name, c, (25,23)) for c in ("#173D80", "white", "#8293AB", "#FFFFFF")]
            return (normal, "disabled selected", disabled_selected, "disabled", disabled, "selected", selected)
        def utility_images(name):
            normal = icon_photo(name, "#174A99", (25,22))
            disabled = icon_photo(name, "#8995A5", (25,22))
            return (normal, "disabled", disabled)
        utility_icons = {name: utility_images(name) for name in ("folder", "paste", "clear")}
        self.rb_zoom=ttk.Radiobutton(mode_row,text="Zoom link",image=source_images("link"),compound="left",variable=self.source_mode_var,value="zoom",command=self._on_source_mode_changed,style="Left.Segment.TRadiobutton")
        self.rb_local=ttk.Radiobutton(mode_row,text="Local video",image=source_images("video"),compound="left",variable=self.source_mode_var,value="local",command=self._on_source_mode_changed,style="Right.Segment.TRadiobutton")
        self.rb_zoom.pack(side=tk.LEFT); self.rb_local.pack(side=tk.LEFT)
        self.source_container=ttk.Frame(src_group); self.source_container.grid(row=1,column=0,columnspan=4,sticky="ew",pady=(0,2)); self.source_container.columnconfigure(0,weight=1)
        self.zoom_frame=ttk.Frame(self.source_container); self.zoom_frame.columnconfigure(0,weight=1)
        self.url_entry=ttk.Entry(self.zoom_frame,textvariable=self.url_var); self.url_entry.grid(row=0,column=0,sticky="ew",padx=(0,8))
        self.paste_url_btn=ttk.Button(self.zoom_frame,text="Paste",style="Utility.TButton",compound="left",image=utility_icons["paste"],command=self._paste_url); self.paste_url_btn.grid(row=0,column=1,padx=(0,5))
        self.clear_url_btn=ttk.Button(self.zoom_frame,text="Clear",style="CompactUtility.TButton",compound="left",image=utility_icons["clear"],command=lambda:self.url_var.set("")); self.clear_url_btn.grid(row=0,column=2)
        self.local_frame=ttk.Frame(self.source_container); self.local_frame.columnconfigure(0,weight=1)
        self.local_file_entry=ttk.Entry(self.local_frame,textvariable=self.local_file_var); self.local_file_entry.grid(row=0,column=0,sticky="ew",padx=(0,8))
        self.browse_file_btn=ttk.Button(self.local_frame,text="Browse…",style="Utility.TButton",compound="left",image=utility_icons["folder"],command=self._browse_local_file); self.browse_file_btn.grid(row=0,column=1,padx=(0,5))
        self.clear_local_btn=ttk.Button(self.local_frame,text="Clear",style="CompactUtility.TButton",compound="left",image=utility_icons["clear"],command=self._clear_local_file); self.clear_local_btn.grid(row=0,column=2)
        title_row=ttk.Frame(src_group); title_row.grid(row=2,column=0,sticky="ew"); title_row.columnconfigure(1,weight=1)
        ttk.Label(title_row,text="Lecture title").grid(row=0,column=0,padx=(0,8))
        self.name_entry=ttk.Entry(title_row,textvariable=self.lecture_name_var); self.name_entry.grid(row=0,column=1,sticky="ew",padx=(0,8))
        self.paste_name_btn=ttk.Button(title_row,text="Paste",style="Utility.TButton",compound="left",image=utility_icons["paste"],command=self._paste_lecture_name); self.paste_name_btn.grid(row=0,column=2,padx=(0,5))
        self.clear_name_btn=ttk.Button(title_row,text="Clear",style="CompactUtility.TButton",compound="left",image=utility_icons["clear"],command=lambda:self.lecture_name_var.set("")); self.clear_name_btn.grid(row=0,column=3)
        def file_card_heading(parent, title, subtitle, icon):
            top = self._heading(parent, title, icon=icon)
            label = ttk.Label(parent, text=subtitle, foreground="#526688", font=("Segoe UI", 9))
            label.grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 2))
            return top, label

        slides=self._card(1,0,1,(0,6))
        file_card_heading(slides,"2. Slides","Optional presentation or notes","slides")
        self.slides_entry=ttk.Entry(slides,textvariable=self.slides_file_var,width=12); self.slides_entry.grid(row=2,column=0,sticky="ew",padx=(0,6))
        self.browse_slides_btn=ttk.Button(slides,text="Browse",style="CompactUtility.TButton",compound="left",image=utility_icons["folder"],command=self._browse_slides_file); self.browse_slides_btn.grid(row=2,column=1,sticky="e")
        out=self._card(1,1,1,(6,0))
        out_top,self.primary_dir_lbl=file_card_heading(out,"3. PDF output","Destination folder","pdf")
        self.video_dir_entry=ttk.Entry(out,textvariable=self.video_dir_var,width=12); self.video_dir_entry.grid(row=2,column=0,sticky="ew",padx=(0,6))
        self.browse_dir1_btn=ttk.Button(out,text="Browse",style="CompactUtility.TButton",compound="left",image=utility_icons["folder"],command=self._browse_primary_dir); self.browse_dir1_btn.grid(row=2,column=1,sticky="e")
        self.pdf_dir_lbl=ttk.Label(out,text="PDF Folder:",foreground="#526688",font=("Segoe UI",9)); self.pdf_dir_lbl.grid(row=3,column=0,columnspan=2,sticky="w",pady=(2,2))
        self.pdf_dir_entry=ttk.Entry(out,textvariable=self.pdf_dir_var,width=12); self.pdf_dir_entry.grid(row=4,column=0,sticky="ew",padx=(0,6))
        self.browse_dir2_btn=ttk.Button(out,text="Browse",style="CompactUtility.TButton",compound="left",image=utility_icons["folder"],command=self._browse_pdf_dir); self.browse_dir2_btn.grid(row=4,column=1,sticky="e")
        out_labels=out_top.winfo_children()[-1]
        out_title=out_labels.winfo_children()[0]
        out_title.pack_forget()
        out_title.grid(row=0,column=0,sticky="w")
        out_labels.columnconfigure(0,weight=1)
        self.same_folder_chk=ttk.Checkbutton(out_labels,text="Same folder",variable=self.same_folder_var,command=self._on_same_folder_toggled,style="Modern.TCheckbutton")
        self.same_folder_chk.grid(row=0,column=1,sticky="e",padx=(4,0))
        self._tooltips.append(_OverflowTooltip(self.same_folder_chk,static_text="Use the same folder for MP4 and PDF (Zoom), or the source video's folder (Local video)."))
        cfg_group=self._card(2); self._heading(cfg_group,"4. Processing settings",icon="settings")
        settings=ttk.Frame(cfg_group); settings.grid(row=1,column=0,sticky="ew"); settings.columnconfigure(1,weight=3); settings.columnconfigure(3,weight=2)
        ttk.Label(settings,text="Processing mode").grid(row=0,column=0,padx=(0,6))
        self.method_combo=ttk.Combobox(settings,textvariable=self.method_var,values=list(TRANSCRIPTION_METHODS),state="readonly",width=16); self.method_combo.grid(row=0,column=1,sticky="ew",padx=(0,12)); self.method_combo.bind("<<ComboboxSelected>>",self._on_method_changed)
        ttk.Label(settings,text="GPU usage").grid(row=0,column=2,padx=(0,6))
        self.profile_combo=ttk.Combobox(settings,textvariable=self.profile_var,values=list(GPU_PROFILES),state="readonly",width=13); self.profile_combo.grid(row=0,column=3,sticky="ew",padx=(0,12)); self.profile_combo.bind("<<ComboboxSelected>>",lambda e:self._save_config())
        self._advanced_btn=ttk.Button(settings,text="Advanced Settings  ▾",command=self._toggle_advanced,style="Link.TButton"); self._advanced_btn.grid(row=0,column=4)
        self._advanced_slot=ttk.Frame(cfg_group)
        self._advanced_slot.columnconfigure(0,weight=1)
        self._advanced_slot.grid(row=2,column=0,sticky="ew",pady=(2,0))
        self._advanced=ttk.Frame(self._advanced_slot)
        self._advanced.columnconfigure(0,weight=1,uniform="advanced_columns"); self._advanced.columnconfigure(1,weight=1,uniform="advanced_columns")
        # Row 2-3: Whisper Speech Model & Lecture Language
        ttk.Label(self._advanced, text="Whisper Speech Model:", font=("Segoe UI", 9, "bold")).grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=0
        )
        ttk.Label(self._advanced, text="Lecture Language:", font=("Segoe UI", 9, "bold")).grid(
            row=0, column=1, sticky="w", pady=0
        )

        self.model_combo = ttk.Combobox(
            self._advanced,
            textvariable=self.model_var,
            values=list(WHISPER_MODELS.keys()),
            state="readonly", width=16,
            font=("Segoe UI", 9),
        )
        self.model_combo.grid(row=1, column=0, sticky="ew", padx=(0, 8), pady=0)
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_changed)

        self.lang_combo = ttk.Combobox(
            self._advanced,
            textvariable=self.lang_var,
            values=list(LANGUAGE_OPTIONS.keys()),
            state="readonly", width=16,
            font=("Segoe UI", 9),
        )
        self.lang_combo.grid(row=1, column=1, sticky="ew", pady=0)
        self.lang_combo.bind("<<ComboboxSelected>>", self._on_lang_changed)

        # Row 4-5: LLM Proofreading & API Key (with Get Key + Paste + Clear)
        ttk.Label(
            self._advanced,
            text="LLM Transcript Proofreading (optional free API):",
            font=("Segoe UI", 9, "bold"),
        ).grid(row=2, column=0, sticky="w", padx=(0, 8), pady=0)
        ttk.Label(
            self._advanced,
            text="LLM API Key (saved locally or env var):",
            font=("Segoe UI", 9, "bold"),
        ).grid(row=2, column=1, sticky="w", pady=0)

        self.llm_combo = ttk.Combobox(
            self._advanced,
            textvariable=self.llm_provider_var,
            values=list(LLM_PROVIDERS.keys()),
            state="readonly", width=16,
            font=("Segoe UI", 9),
        )
        self.llm_combo.grid(row=3, column=0, sticky="ew", padx=(0, 8), pady=0)
        self.llm_combo.bind("<<ComboboxSelected>>", self._on_llm_provider_changed)

        key_box = ttk.Frame(self._advanced)
        key_box.grid(row=3, column=1, sticky="ew", pady=0)
        key_box.columnconfigure(0, weight=1)
        self.llm_key_entry = ttk.Entry(key_box, textvariable=self.llm_api_key_var, show="*", width=10, font=("Segoe UI", 9))
        self.llm_key_entry.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.llm_key_entry.bind("<FocusOut>", lambda _e: self._save_config())
        self.get_llm_key_btn = ttk.Button(key_box, text="Get key ↗", width=9, command=self._open_llm_key_page)
        self.get_llm_key_btn.grid(row=0, column=1, padx=(0, 4))
        self.paste_llm_key_btn = ttk.Button(key_box, text="",style="CompactUtility.TButton",compound="image",image=utility_icons["paste"], width=0, command=self._paste_llm_key)
        self.paste_llm_key_btn.grid(row=0, column=2, padx=(0, 4))
        self.clear_llm_key_btn = ttk.Button(key_box, text="",style="CompactUtility.TButton",compound="image",image=utility_icons["clear"], width=0, command=self._clear_llm_key)
        self.clear_llm_key_btn.grid(row=0, column=3)
        self._tooltips.append(_OverflowTooltip(self.paste_llm_key_btn, static_text="Paste API key"))
        self._tooltips.append(_OverflowTooltip(self.clear_llm_key_btn, static_text="Clear API key"))

        # Row 6-7: Video & Audio Quality
        ttk.Label(self._advanced, text="Saved Video Quality:", font=("Segoe UI", 9, "bold")).grid(
            row=4, column=0, sticky="w", padx=(0, 8), pady=0
        )
        ttk.Label(self._advanced, text="Saved Audio Quality:", font=("Segoe UI", 9, "bold")).grid(
            row=4, column=1, sticky="w", pady=0
        )

        self.video_q_combo = ttk.Combobox(
            self._advanced,
            textvariable=self.video_q_var,
            values=list(VIDEO_QUALITY_PROFILES.keys()),
            state="readonly", width=16,
            font=("Segoe UI", 9),
        )
        self.video_q_combo.grid(row=5, column=0, sticky="ew", padx=(0, 8), pady=0)
        self.video_q_combo.bind("<<ComboboxSelected>>", lambda _e: self._save_config())

        self.audio_q_combo = ttk.Combobox(
            self._advanced,
            textvariable=self.audio_q_var,
            values=list(AUDIO_QUALITY_PROFILES.keys()),
            state="readonly", width=16,
            font=("Segoe UI", 9),
        )
        self.audio_q_combo.grid(row=5, column=1, sticky="ew", pady=0)
        self.audio_q_combo.bind("<<ComboboxSelected>>", lambda _e: self._save_config())

        # Row 8-9: Speaker Webcam Filter (3-mode selector: Balanced / Strict / Off)
        ttk.Label(
            self._advanced,
            text="Speaker Webcam Filter (PDF):",
            font=("Segoe UI", 9, "bold"),
        ).grid(row=6, column=0, columnspan=2, sticky="w", pady=0)

        self.cam_filter_combo = ttk.Combobox(
            self._advanced,
            textvariable=self.cam_filter_mode_var,
            values=list(CAMERA_FILTER_MODES.keys()),
            state="readonly", width=16,
            font=("Segoe UI", 9),
        )
        self.cam_filter_combo.grid(row=7, column=0, columnspan=2, sticky="ew")
        self.cam_filter_combo.bind("<<ComboboxSelected>>", lambda _e: self._save_config())

        self._advanced.grid(row=0,column=0,sticky="ew")
        self._advanced_cover=tk.Frame(self._advanced_slot, background="white", borderwidth=0, highlightthickness=0, takefocus=False)
        self._advanced_reveal_job=None
        self._advanced_slot.grid_remove()
        actions=self._card(3); actions.columnconfigure(1,weight=1); actions.columnconfigure(0,weight=0)
        # Preserve the previous button's footprint at the current DPI.
        probe = ttk.Button(actions, text="Generate PDF", image=self._section_icon("play",22),
                           compound="left", style="LegacyPrimary.TButton")
        old_w, old_h = probe.winfo_reqwidth(), probe.winfo_reqheight()
        probe.destroy()
        start_holder = ttk.Frame(actions, width=old_w, height=old_h)
        start_holder.grid(row=0,column=0,padx=(0,14),sticky="ns")
        start_holder.pack_propagate(False)
        self.start_btn=ttk.Button(start_holder,text="Generate PDF",command=self._start_pipeline,style="Primary.TButton", compound="left", image=(self._primary_play_images[0], "disabled", self._primary_play_images[1]))
        primary_style=ttk.Style(self)
        for font_size in (16, 15, 14, 13):
            primary_style.configure("Primary.TButton", font=("Georgia",font_size,"bold"))
            if self.start_btn.winfo_reqwidth() <= old_w and self.start_btn.winfo_reqheight() <= old_h:
                break
        self.start_btn.pack(fill=tk.BOTH,expand=True)
        status=ttk.Frame(actions); status.grid(row=0,column=1,sticky="ew",padx=(0,14)); status.columnconfigure(0,weight=1)
        status_line=ttk.Frame(status); status_line.grid(row=0,column=0,columnspan=2,sticky="ew",pady=(0,3))
        dot=tk.Canvas(status_line,width=14,height=14,highlightthickness=0,bg="white"); dot.pack(side=tk.LEFT,padx=(0,6))
        dot_id=dot.create_oval(2,2,12,12,fill="#99A2B5",outline="")
        self.status_lbl=ttk.Label(status_line,textvariable=self.status_var,font=("Segoe UI",10)); self.status_lbl.pack(side=tk.LEFT,fill=tk.X,expand=True)
        def status_color(*_):
            v=self.status_var.get().lower(); dot.itemconfigure(dot_id,fill="#99A2B5" if v.startswith("ready") else "#D34A4A" if "error" in v else "#21A36B" if "completed" in v else "#1769E8")
        self.status_var.trace_add("write",status_color)
        self._progress_var=tk.DoubleVar(value=0); self._percent_var=tk.StringVar(value="0%")
        self._progress_var.trace_add("write",lambda *_:self._percent_var.set(f"{self._progress_var.get():.0f}%"))
        self.progress=_RoundedProgress(status,self._progress_var); self.progress.grid(row=1,column=0,sticky="ew")
        ttk.Label(status,textvariable=self._percent_var).grid(row=1,column=1,padx=(8,0))
        self.open_folder_btn=ttk.Button(actions,text="Open Output Folder",image=icon_photo("output", "#1255D8", (23,23)),compound="left",command=self._open_output_folder,style="Output.TButton"); self.open_folder_btn.grid(row=0,column=2,sticky="ns")
        # One rounded card for the toolbar and its collapsible log.
        log_card=self._card(4,inset=(8,4),bottom=12,expand_y=True)
        log_card.columnconfigure(0,weight=1)
        log_card.rowconfigure(1,weight=1)
        footer=ttk.Frame(log_card)
        footer.grid(row=0,column=0,sticky="ew")
        self._log_btn=ttk.Button(footer,text="▾  Show Log",command=self._toggle_log,style="Link.TButton"); self._log_btn.pack(side=tk.LEFT)
        self.copy_log_btn=ttk.Button(footer,text="Copy Log",command=self._copy_full_log); self.copy_log_btn.pack(side=tk.LEFT,padx=8)
        self._log_frame=ttk.Frame(log_card)
        self._log_frame.grid(row=1,column=0,sticky="nsew")
        self._log_frame.columnconfigure(0,weight=1)
        self._log_frame.rowconfigure(1,weight=1)
        separator=tk.Frame(self._log_frame,height=1,bg="#D5E2F7",bd=0,highlightthickness=0)
        separator.grid(row=0,column=0,sticky="ew",pady=(3,4))
        log_content=ttk.Frame(self._log_frame)
        log_content.grid(row=1,column=0,sticky="nsew")
        log_content.columnconfigure(0,weight=1)
        log_content.rowconfigure(0,weight=1)
        self.log_text=tk.Text(log_content,height=4,wrap=tk.WORD,font=("Segoe UI",9),state=tk.DISABLED,bg="#F5F8FC",fg="#172B4D",relief="flat",borderwidth=0,highlightthickness=0,padx=4,pady=2)
        self.log_text.grid(row=0,column=0,sticky="nsew"); scrollbar=ttk.Scrollbar(log_content,orient=tk.VERTICAL,command=self.log_text.yview,style="Log.Vertical.TScrollbar"); scrollbar.grid(row=0,column=1,sticky="ns"); self.log_text.configure(yscrollcommand=scrollbar.set)
        self._log_frame.grid_remove()
        self._body.rowconfigure(5,weight=0)
        self._body.rowconfigure(6,weight=1)
        self.after_idle(self._refresh_card_heights)

    def _show_about_dialog(self) -> None:
        win = tk.Toplevel(self)
        win.withdraw()
        win.title(f"About {app_version.APP_NAME}")
        win.configure(background="#FFFFFF")
        win.transient(self)
        win.resizable(False, False)
        try:
            win.iconbitmap(str(get_resource_root() / "assets" / "app_icon.ico"))
        except (tk.TclError, OSError):
            pass

        frm = ttk.Frame(win, padding=(16, 14))
        frm.pack(fill=tk.BOTH, expand=True)

        if self._brand_icon:
            ttk.Label(frm, image=self._brand_icon).pack(anchor="w", pady=(0, 8))
        ttk.Label(
            frm,
            text=f"{app_version.APP_NAME}  v{app_version.__version__}",
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w")

        ttk.Label(
            frm,
            text="Convert Zoom cloud recordings and local lecture videos into structured PDF transcripts with slides.",
            font=("Segoe UI", 9),
            wraplength=440,
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(4, 8))

        author = str(getattr(app_version, "APP_AUTHOR", "") or "").strip()
        if author:
            ttk.Label(frm, text=f"Developer: {author}", font=("Segoe UI", 9, "bold")).pack(
                anchor="w", pady=(0, 6)
            )

        ttk.Separator(frm, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=(2, 8))

        ttk.Label(frm, text="Powered by open-source tools & libraries:", font=("Segoe UI", 9, "bold")).pack(
            anchor="w", pady=(0, 3)
        )
        libs_text = (
            "• faster-whisper & CTranslate2 (speech recognition)\n"
            "• OpenCV & NumPy (keyframe extraction & webcam filtering)\n"
            "• LibreOffice & PyMuPDF (native .pptx slide rendering)\n"
            "• Pillow & fpdf2 (PDF layout & typography)\n"
            "• FFmpeg & Playwright (media processing & Zoom capture)"
        )
        ttk.Label(frm, text=libs_text, font=("Segoe UI", 8), justify=tk.LEFT).pack(
            anchor="w", pady=(0, 8)
        )

        ttk.Label(frm, text="Built with Python", font=("Segoe UI", 8), foreground="#526688").pack(anchor="w", pady=(0, 6))

        github_url = str(getattr(app_version, "GITHUB_URL", "") or "").strip()
        donate_url = str(getattr(app_version, "DONATE_URL", "") or "").strip()
        if github_url or donate_url:
            ttk.Separator(frm, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=(0, 8))
            links_box = ttk.Frame(frm)
            links_box.pack(fill=tk.X, pady=(0, 6))

            def add_link_row(row_idx: int, label_text: str, url: str) -> None:
                ttk.Label(links_box, text=label_text, font=("Segoe UI", 9, "bold")).grid(
                    row=row_idx, column=0, sticky="w", pady=(0, 3)
                )
                link_lbl = tk.Label(
                    links_box,
                    text=url,
                    font=("Segoe UI", 9, "underline"),
                    bg="#FFFFFF",
                    fg="#0955E8",
                    cursor="hand2",
                )
                link_lbl.grid(row=row_idx, column=1, sticky="w", padx=(8, 0), pady=(0, 3))
                link_lbl.bind("<Button-1>", lambda _e, u=url: webbrowser.open(u))

            r_idx = 0
            if github_url:
                add_link_row(r_idx, "GitHub:", github_url)
                r_idx += 1
            if donate_url:
                add_link_row(r_idx, "Support / Donate:", donate_url)

        disclaimer = str(getattr(app_version, "DISCLAIMER", "") or "").strip()
        if disclaimer:
            ttk.Separator(frm, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=(2, 6))
            ttk.Label(
                frm,
                text=disclaimer,
                font=("Segoe UI", 8),
                foreground="#64748B",
                wraplength=440,
                justify=tk.LEFT,
            ).pack(anchor="w", pady=(0, 6))

        btn_bar = ttk.Frame(frm)
        btn_bar.pack(fill=tk.X, pady=(4, 0))
        check_upd_btn = ttk.Button(
            btn_bar,
            text="Check for Updates",
            command=lambda: self._start_update_check(manual=True, parent_win=win, trigger_btn=check_upd_btn),
        )
        check_upd_btn.pack(side=tk.LEFT)
        close_btn = ttk.Button(btn_bar, text="Close", width=10, command=win.destroy)
        close_btn.pack(side=tk.RIGHT)
        win.bind("<Escape>", lambda _e: win.destroy())

        win.update_idletasks()
        left, top, right, bottom = self._get_work_area()
        pw, ph = self.winfo_width(), self.winfo_height()
        px, py = self.winfo_rootx(), self.winfo_rooty()
        ww, wh = win.winfo_reqwidth(), win.winfo_reqheight()
        cx = max(left + 12, min(px + (pw - ww) // 2, max(left + 12, right - ww - 12)))
        cy = max(top + 12, min(py + (ph - wh) // 2, max(top + 12, bottom - wh - 12)))
        win.geometry(f"+{cx}+{cy}")
        win.deiconify()
        win.grab_set()
        win.lift()
        close_btn.focus_set()

    def _schedule_auto_update_check(self) -> None:
        if self._closing or self._update_check_in_progress:
            return
        try:
            from . import updater

            if updater.should_auto_check({"last_update_check_ts": self._last_update_check_ts}):
                self._start_update_check(manual=False)
        except Exception:
            pass

    def _start_update_check(
        self,
        manual: bool = False,
        parent_win: Optional[tk.Toplevel] = None,
        trigger_btn: Optional[ttk.Button] = None,
    ) -> None:
        if self._closing or self._update_check_in_progress:
            return
        self._update_check_in_progress = True
        if trigger_btn is not None and trigger_btn.winfo_exists():
            trigger_btn.configure(state=tk.DISABLED, text="Checking...")

        def worker() -> None:
            from . import updater

            result = updater.check_for_updates()
            if not self._closing:
                self.after(
                    0,
                    lambda r=result: self._handle_update_check_result(
                        r,
                        manual=manual,
                        parent_win=parent_win,
                        trigger_btn=trigger_btn,
                    ),
                )

        threading.Thread(target=worker, daemon=True).start()

    def _handle_update_check_result(
        self,
        result: object,
        manual: bool,
        parent_win: Optional[tk.Toplevel] = None,
        trigger_btn: Optional[ttk.Button] = None,
    ) -> None:
        self._update_check_in_progress = False
        if self._closing:
            return

        if trigger_btn is not None and trigger_btn.winfo_exists():
            trigger_btn.configure(state=tk.NORMAL, text="Check for Updates")

        status = getattr(result, "status", "error")
        release = getattr(result, "release", None)
        cur_ver = str(getattr(result, "current_version", app_version.__version__))
        err_msg = str(getattr(result, "error", "") or "")

        if status in ("update_available", "up_to_date", "no_releases"):
            import time as _time

            self._last_update_check_ts = int(_time.time())
            self._save_config()

        dialog_parent: tk.Misc = (
            parent_win if (parent_win is not None and parent_win.winfo_exists()) else self
        )

        if status == "update_available" and release is not None:
            if not manual and release.version == self._skipped_update_version:
                return
            if parent_win is not None and parent_win.winfo_exists():
                try:
                    parent_win.destroy()
                except Exception:
                    pass
            self._show_update_dialog(release)
            return

        if not manual:
            return

        if status in ("up_to_date", "no_releases"):
            messagebox.showinfo(
                "No Updates Available",
                f"You are using the latest version of {app_version.APP_NAME} (v{cur_ver}).",
                parent=dialog_parent,
            )
        else:
            messagebox.showwarning(
                "Update Check Failed",
                f"Could not check for updates right now.\n\n{err_msg}",
                parent=dialog_parent,
            )

    def _exit_for_update(self) -> None:
        self._save_config()
        self._closing = True
        for attr in ("_visual_refresh_job", "_advanced_reveal_job", "_geometry_job"):
            job = getattr(self, attr, None)
            if job is not None:
                try:
                    self.after_cancel(job)
                except Exception:
                    pass
                setattr(self, attr, None)
        self.destroy()

    def _show_update_dialog(self, release: object) -> None:
        from . import updater

        rel_ver = str(getattr(release, "version", "") or "")
        rel_url = str(getattr(release, "html_url", "") or "")
        rel_notes = str(getattr(release, "release_notes", "") or "").strip()
        inst_url = str(getattr(release, "installer_url", "") or "").strip()
        inst_size = int(getattr(release, "installer_size", 0) or 0)
        has_sha = bool(str(getattr(release, "sha256_url", "") or "").strip())

        win = tk.Toplevel(self)
        win.withdraw()
        win.title(f"Update Available — {app_version.APP_NAME}")
        win.configure(background="#FFFFFF")
        win.transient(self)
        win.resizable(False, False)
        try:
            win.iconbitmap(str(get_resource_root() / "assets" / "app_icon.ico"))
        except (tk.TclError, OSError):
            pass

        frm = ttk.Frame(win, padding=(16, 14))
        frm.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            frm,
            text=f"{app_version.APP_NAME} v{rel_ver} is available",
            font=("Segoe UI", 12, "bold"),
            foreground="#102B68",
        ).pack(anchor="w")

        size_hint = f"  •  {inst_size / (1024 * 1024):.1f} MB" if inst_size > 0 else ""
        sha_hint = "  •  SHA-256 verified" if (inst_url and has_sha) else ""
        ttk.Label(
            frm,
            text=f"Current version: v{app_version.__version__}  →  New version: v{rel_ver}{size_hint}{sha_hint}",
            font=("Segoe UI", 9),
            foreground="#526688",
        ).pack(anchor="w", pady=(3, 8))

        ttk.Label(frm, text="What's new:", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 3))
        notes_wrap = ttk.Frame(frm)
        notes_wrap.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        notes_wrap.columnconfigure(0, weight=1)
        notes_txt = tk.Text(
            notes_wrap,
            width=58,
            height=7,
            wrap=tk.WORD,
            font=("Segoe UI", 9),
            bg="#F5F8FC",
            fg="#172B4D",
            relief=tk.SOLID,
            borderwidth=1,
            padx=6,
            pady=4,
        )
        notes_txt.insert("1.0", rel_notes or "Bug fixes and improvements. See the GitHub release page for details.")
        notes_txt.configure(state=tk.DISABLED)
        notes_txt.grid(row=0, column=0, sticky="nsew")
        notes_sb = ttk.Scrollbar(notes_wrap, orient=tk.VERTICAL, command=notes_txt.yview, style="Log.Vertical.TScrollbar")
        notes_sb.grid(row=0, column=1, sticky="ns")
        notes_txt.configure(yscrollcommand=notes_sb.set)

        dl_status_var = tk.StringVar(value="")
        dl_pct_var = tk.DoubleVar(value=0.0)
        dl_pct_text = tk.StringVar(value="0%")
        dl_pct_var.trace_add("write", lambda *_: dl_pct_text.set(f"{dl_pct_var.get():.0f}%"))

        dl_box = ttk.Frame(frm)
        dl_box.columnconfigure(0, weight=1)
        ttk.Label(dl_box, textvariable=dl_status_var, font=("Segoe UI", 8), foreground="#174A99").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 3)
        )
        dl_bar = _RoundedProgress(dl_box, dl_pct_var)
        dl_bar.grid(row=1, column=0, sticky="ew")
        ttk.Label(dl_box, textvariable=dl_pct_text, font=("Segoe UI", 8)).grid(row=1, column=1, padx=(8, 0))

        download_cancelled = {"flag": False}
        downloading = {"flag": False}

        btn_bar = ttk.Frame(frm)
        btn_bar.pack(fill=tk.X, pady=(6, 0))

        def on_close_dialog() -> None:
            if downloading["flag"]:
                download_cancelled["flag"] = True
            if win.winfo_exists():
                win.destroy()

        def on_skip() -> None:
            self._skipped_update_version = rel_ver
            self._save_config()
            if win.winfo_exists():
                win.destroy()

        def on_open_page() -> None:
            if rel_url:
                webbrowser.open(rel_url)

        def on_download_and_install() -> None:
            if downloading["flag"]:
                return
            if self.worker_thread and self.worker_thread.is_alive():
                ok_stop = messagebox.askyesno(
                    "Transcription in Progress",
                    "A lecture is currently being processed.\n\n"
                    "Installing the update will stop the current task and close the app. Continue?",
                    icon="warning",
                    parent=win,
                )
                if not ok_stop:
                    return

            downloading["flag"] = True
            download_cancelled["flag"] = False
            dl_box.pack(fill=tk.X, pady=(0, 8), before=btn_bar)
            dl_pct_var.set(0.0)
            dl_status_var.set("Downloading installer...")
            install_btn.configure(state=tk.DISABLED)
            skip_btn.configure(state=tk.DISABLED)
            later_btn.configure(text="Cancel")
            win.update_idletasks()

            def on_progress(done_bytes: int, total_bytes: int) -> None:
                if download_cancelled["flag"] or not win.winfo_exists():
                    return
                if total_bytes > 0:
                    pct = min(99.0, (done_bytes / total_bytes) * 100.0)
                    done_mb = done_bytes / (1024 * 1024)
                    tot_mb = total_bytes / (1024 * 1024)
                    msg = f"Downloading installer... {done_mb:.1f} / {tot_mb:.1f} MB"
                else:
                    pct = 0.0
                    msg = f"Downloading installer... {done_bytes / (1024 * 1024):.1f} MB"
                win.after(0, lambda p=pct, m=msg: (dl_pct_var.set(p), dl_status_var.set(m)) if win.winfo_exists() else None)

            def dl_worker() -> None:
                try:
                    installer_path = updater.download_and_verify_installer(
                        release,  # type: ignore[arg-type]
                        progress_cb=on_progress,
                        is_cancelled=lambda: download_cancelled["flag"] or self._closing,
                    )
                    if download_cancelled["flag"] or self._closing:
                        return

                    def finish_install() -> None:
                        if not win.winfo_exists():
                            return
                        dl_pct_var.set(100.0)
                        dl_status_var.set("Verified. Launching installer...")
                        win.update_idletasks()
                        try:
                            if self.worker_thread and self.worker_thread.is_alive():
                                runner.terminate_active_process()
                            updater.launch_installer(installer_path)
                        except Exception as launch_exc:
                            downloading["flag"] = False
                            install_btn.configure(state=tk.NORMAL)
                            skip_btn.configure(state=tk.NORMAL)
                            later_btn.configure(text="Later")
                            dl_status_var.set("Failed to launch installer.")
                            messagebox.showerror(
                                "Installer Error",
                                f"Downloaded installer could not be started:\n{launch_exc}",
                                parent=win,
                            )
                            return
                        win.destroy()
                        self._exit_for_update()

                    win.after(0, finish_install)
                except Exception as exc:
                    def on_dl_error(err_text: str = str(exc)) -> None:
                        downloading["flag"] = False
                        if not win.winfo_exists():
                            return
                        install_btn.configure(state=tk.NORMAL)
                        skip_btn.configure(state=tk.NORMAL)
                        later_btn.configure(text="Later")
                        if download_cancelled["flag"]:
                            return
                        dl_status_var.set("Download failed.")
                        messagebox.showerror(
                            "Update Failed",
                            f"Could not download or verify the update:\n\n{err_text}",
                            parent=win,
                        )

                    if win.winfo_exists():
                        win.after(0, on_dl_error)

            threading.Thread(target=dl_worker, daemon=True).start()

        skip_btn = ttk.Button(btn_bar, text="Skip This Version", command=on_skip)
        skip_btn.pack(side=tk.LEFT)

        later_btn = ttk.Button(btn_bar, text="Later", width=9, command=on_close_dialog)
        later_btn.pack(side=tk.RIGHT, padx=(6, 0))

        if inst_url:
            install_btn = ttk.Button(
                btn_bar,
                text="Download & Install",
                style="Output.TButton",
                command=on_download_and_install,
            )
            install_btn.pack(side=tk.RIGHT, padx=(6, 0))
            if rel_url:
                ttk.Button(btn_bar, text="Release Page ↗", command=on_open_page).pack(side=tk.RIGHT)
        else:
            install_btn = ttk.Button(
                btn_bar,
                text="Open Release Page ↗",
                style="Output.TButton",
                command=on_open_page,
            )
            install_btn.pack(side=tk.RIGHT, padx=(6, 0))

        win.protocol("WM_DELETE_WINDOW", on_close_dialog)
        win.bind("<Escape>", lambda _e: on_close_dialog())

        win.update_idletasks()
        left, top, right, bottom = self._get_work_area()
        pw, ph = self.winfo_width(), self.winfo_height()
        px, py = self.winfo_rootx(), self.winfo_rooty()
        ww, wh = win.winfo_reqwidth(), win.winfo_reqheight()
        cx = max(left + 12, min(px + (pw - ww) // 2, max(left + 12, right - ww - 12)))
        cy = max(top + 12, min(py + (ph - wh) // 2, max(top + 12, bottom - wh - 12)))
        win.geometry(f"+{cx}+{cy}")
        win.deiconify()
        win.grab_set()
        win.lift()
        install_btn.focus_set()

    def _is_english_only_model(self) -> bool:
        model_id = WHISPER_MODELS.get(self.model_var.get(), "")
        return "distil" in model_id or model_id.endswith(".en")

    def _get_method_code(self) -> str:
        return TRANSCRIPTION_METHODS.get(self.method_var.get(), "hybrid")

    def _get_llm_provider_cfg(self) -> Dict[str, str]:
        return LLM_PROVIDERS.get(
            self.llm_provider_var.get(),
            {"code": "none", "model": "", "env_var": "", "label": "", "key_url": ""},
        )

    def _open_llm_key_page(self) -> None:
        llm_cfg = self._get_llm_provider_cfg()
        url = (llm_cfg.get("key_url") or "").strip()
        if url:
            webbrowser.open(url)

    def _on_llm_provider_changed(self, _event: object = None) -> None:
        if str(self.start_btn.cget("state")) == str(tk.DISABLED):
            return
        if self._get_method_code() != "hybrid":
            self.llm_combo.configure(state=tk.DISABLED)
            self.llm_key_entry.configure(state=tk.DISABLED)
            self.get_llm_key_btn.configure(state=tk.DISABLED)
            self.paste_llm_key_btn.configure(state=tk.DISABLED)
            self.clear_llm_key_btn.configure(state=tk.DISABLED)
            self._save_config()
            return
        self.llm_combo.configure(state="readonly")
        llm_cfg = self._get_llm_provider_cfg()
        provider = llm_cfg["code"]
        if provider != self._active_key_provider:
            if self._active_key_provider not in ("", "none"):
                settings_store.set_api_key({}, self._active_key_provider, self.llm_api_key_var.get())
            self._active_key_provider = provider
            self.llm_api_key_var.set(
                settings_store.get_api_key({}, provider) if provider not in ("", "none") else ""
            )
        if getattr(self, "_get_key_tooltip", None) is not None:
            hint = (llm_cfg.get("key_hint") or "").strip()
            url = (llm_cfg.get("key_url") or "").strip()
            self._get_key_tooltip.static_text = hint or (f"Open {url}" if url else "")
        if llm_cfg["code"] == "none":
            self.llm_key_entry.configure(state=tk.DISABLED)
            self.get_llm_key_btn.configure(state=tk.DISABLED)
            self.paste_llm_key_btn.configure(state=tk.DISABLED)
            self.clear_llm_key_btn.configure(state=tk.DISABLED)
        else:
            self.llm_key_entry.configure(state=tk.NORMAL)
            self.get_llm_key_btn.configure(state=tk.NORMAL if llm_cfg.get("key_url") else tk.DISABLED)
            self.paste_llm_key_btn.configure(state=tk.NORMAL)
            self.clear_llm_key_btn.configure(state=tk.NORMAL)
        self._save_config()

    def _on_lang_changed(self, _event: object = None) -> None:
        if self._get_method_code() != "vtt" and not self._is_english_only_model():
            self._last_whisper_lang_label = self.lang_var.get()
        self._save_config()

    def _on_method_changed(self, _event: object = None) -> None:
        if str(self.start_btn.cget("state")) == str(tk.DISABLED):
            return
        method_code = self._get_method_code()
        if method_code == "vtt":
            if self.lang_var.get() in LANGUAGE_OPTIONS:
                self._last_whisper_lang_label = self.lang_var.get()
            self.model_combo.configure(state=tk.DISABLED)
            self.lang_var.set("Auto-detect")
            self.lang_combo.configure(state=tk.DISABLED)
        else:
            self.model_combo.configure(state="readonly")
            if self._last_whisper_lang_label in LANGUAGE_OPTIONS:
                self.lang_var.set(self._last_whisper_lang_label)
            self._on_model_changed()
        self._on_llm_provider_changed()

    def _on_model_changed(self, _event: object = None) -> None:
        if self._get_method_code() == "vtt":
            return
        en_label = "English (en)"
        if self._is_english_only_model():
            cur = self.lang_var.get()
            if cur != en_label and cur in LANGUAGE_OPTIONS:
                self._last_whisper_lang_label = cur
            self.lang_var.set(en_label)
            self.lang_combo.configure(state=tk.DISABLED)
        else:
            if str(self.start_btn.cget("state")) != str(tk.DISABLED):
                self.lang_combo.configure(state="readonly")
                if self.lang_var.get() == en_label and self._last_whisper_lang_label in LANGUAGE_OPTIONS:
                    self.lang_var.set(self._last_whisper_lang_label)
        self._save_config()

    def _set_pdf_folder_row_visible(self, visible: bool) -> None:
        if visible:
            self.pdf_dir_lbl.grid()
            self.pdf_dir_entry.grid()
            self.browse_dir2_btn.grid()
            self.pdf_dir_entry.configure(state=tk.NORMAL)
            self.browse_dir2_btn.configure(state=tk.NORMAL)
        else:
            self.pdf_dir_lbl.grid_remove()
            self.pdf_dir_entry.grid_remove()
            self.browse_dir2_btn.grid_remove()
        self._sync_minsize_for_pdf_row(visible)

    def _sync_local_pdf_dir_from_source(self) -> None:
        """Keep local PDF output folder synchronized with the source video folder when checkbox is checked."""
        if not self.local_same_folder_var.get():
            return
        cur_local = self.local_file_var.get().strip()
        if not cur_local:
            return
        p = Path(cur_local).expanduser()
        if p.is_file():
            self.local_pdf_dir_var.set(str(p.resolve().parent))
        elif p.is_dir():
            self.local_pdf_dir_var.set(str(p.resolve()))

    def _on_local_file_path_edited(self, *_args: object) -> None:
        if self.source_mode_var.get() == "local":
            self._sync_local_pdf_dir_from_source()

    def _on_source_mode_changed(self) -> None:
        mode = self.source_mode_var.get()
        is_running = str(self.start_btn.cget("state")) == str(tk.DISABLED)
        if mode == "zoom":
            self.local_frame.grid_forget()
            self.zoom_frame.grid(row=0, column=0, sticky="ew")
            self.start_btn.configure(text="Generate PDF")
            self.video_dir_entry.configure(textvariable=self.video_dir_var)
            self.same_folder_chk.configure(
                text="Same folder",
                variable=self.same_folder_var,
                state=tk.DISABLED if is_running else tk.NORMAL,
            )
            self.video_dir_entry.configure(state=tk.DISABLED if is_running else tk.NORMAL)
            self.browse_dir1_btn.configure(state=tk.DISABLED if is_running else tk.NORMAL)
            self.video_q_combo.configure(state=tk.DISABLED if is_running else "readonly")
            self.audio_q_combo.configure(state=tk.DISABLED if is_running else "readonly")
            self._on_same_folder_toggled()
        else:
            self.zoom_frame.grid_forget()
            self.local_frame.grid(row=0, column=0, sticky="ew")
            self.start_btn.configure(text="Generate PDF")
            if not self.local_file_var.get().strip():
                fallback_dir = self.local_browse_dir or str(Path.home() / "Downloads")
                self.local_file_var.set(fallback_dir)
            self.video_dir_entry.configure(textvariable=self.local_pdf_dir_var)
            self.same_folder_chk.configure(
                text="Same folder",
                variable=self.local_same_folder_var,
                state=tk.DISABLED if is_running else tk.NORMAL,
            )
            self.primary_dir_lbl.configure(text="PDF Output:")
            self._set_pdf_folder_row_visible(False)
            self.video_q_combo.configure(state=tk.DISABLED)
            self.audio_q_combo.configure(state=tk.DISABLED)
            self._on_same_folder_toggled()
        self._save_config()

    def _on_same_folder_toggled(self) -> None:
        is_running = str(self.start_btn.cget("state")) == str(tk.DISABLED)
        if self.source_mode_var.get() == "local":
            if self.local_same_folder_var.get():
                self._sync_local_pdf_dir_from_source()
                self.video_dir_entry.configure(state=tk.DISABLED)
                self.browse_dir1_btn.configure(state=tk.DISABLED)
            else:
                self.video_dir_entry.configure(state=tk.DISABLED if is_running else tk.NORMAL)
                self.browse_dir1_btn.configure(state=tk.DISABLED if is_running else tk.NORMAL)
            self._save_config()
            return

        if self.same_folder_var.get():
            self.primary_dir_lbl.configure(text="MP4 & PDF:")
            self._set_pdf_folder_row_visible(False)
        else:
            self.primary_dir_lbl.configure(text="MP4 Folder:")
            self._set_pdf_folder_row_visible(True)
        self._save_config()

    def _paste_url(self) -> None:
        try:
            self.url_var.set(self.clipboard_get().strip())
        except tk.TclError:
            pass

    def _clear_local_file(self) -> None:
        self.local_file_var.set("")
        self._save_config()

    def _paste_lecture_name(self) -> None:
        try:
            self.lecture_name_var.set(self.clipboard_get().strip())
        except tk.TclError:
            pass

    def _paste_llm_key(self) -> None:
        if str(self.llm_key_entry.cget("state")) == str(tk.DISABLED):
            return
        try:
            self.llm_api_key_var.set(self.clipboard_get().strip())
            self._save_config()
        except tk.TclError:
            pass

    def _clear_llm_key(self) -> None:
        if str(self.llm_key_entry.cget("state")) == str(tk.DISABLED):
            return
        self.llm_api_key_var.set("")
        if self._active_key_provider not in ("", "none"):
            settings_store.clear_api_key({}, self._active_key_provider)
        self._save_config()

    def _browse_slides_file(self) -> None:
        downloads_dir = str(Path.home() / "Downloads")
        cur_slides = self.slides_file_var.get().strip()
        cur_local = self.local_file_var.get().strip()
        if cur_slides and Path(cur_slides).expanduser().exists():
            p_s = Path(cur_slides).expanduser()
            start_dir = str(p_s.parent if p_s.is_file() else p_s)
        elif cur_local and Path(cur_local).expanduser().exists():
            p_l = Path(cur_local).expanduser()
            start_dir = str(p_l.parent if p_l.is_file() else p_l)
        else:
            start_dir = self.local_browse_dir if Path(self.local_browse_dir).exists() else downloads_dir

        chosen = filedialog.askopenfilename(
            title="Select Lecture Presentation or Notes",
            initialdir=start_dir,
            filetypes=[
                ("Presentations & Docs", "*.pptx *.docx *.txt *.md"),
                ("PowerPoint Presentations", "*.pptx"),
                ("Word Documents", "*.docx"),
                ("All Files", "*.*"),
            ],
            parent=self,
        )
        if chosen:
            self.slides_file_var.set(str(Path(chosen).resolve()))
            self._save_config()

    def _clear_slides_file(self) -> None:
        self.slides_file_var.set("")
        self._save_config()

    def _browse_local_file(self) -> None:
        downloads_dir = str(Path.home() / "Downloads")
        cur_val = self.local_file_var.get().strip()
        if cur_val:
            cur_path = Path(cur_val).expanduser()
            if cur_path.is_file():
                start_dir = str(cur_path.parent)
            elif cur_path.is_dir():
                start_dir = str(cur_path)
            else:
                start_dir = self.local_browse_dir if Path(self.local_browse_dir).exists() else downloads_dir
        else:
            start_dir = self.local_browse_dir if Path(self.local_browse_dir).exists() else downloads_dir

        chosen = filedialog.askopenfilename(
            title="Select Lecture Video File",
            initialdir=start_dir,
            filetypes=[
                ("Video Files", "*.mp4 *.mkv *.mov *.avi *.webm *.m4v"),
                ("All Files", "*.*"),
            ],
            parent=self,
        )
        if chosen:
            p = Path(chosen).resolve()
            self.local_file_var.set(str(p))
            self.local_browse_dir = str(p.parent)

            new_auto_title = extract_clean_title(p.stem, "") or sanitize_filename(p.stem)
            cur_title = self.lecture_name_var.get().strip()
            if not cur_title or cur_title == self._last_auto_title:
                self.lecture_name_var.set(new_auto_title)
            self._last_auto_title = new_auto_title

            if self.local_same_folder_var.get():
                self.local_pdf_dir_var.set(str(p.parent))

            if not self.slides_file_var.get().strip():
                from .slides_context import find_sidecar_slides_file

                sidecar_pptx = find_sidecar_slides_file(p)
                if sidecar_pptx is not None:
                    self.slides_file_var.set(str(sidecar_pptx))
            self._save_config()

    def _browse_primary_dir(self) -> None:
        is_local = self.source_mode_var.get() == "local"
        target_var = self.local_pdf_dir_var if is_local else self.video_dir_var
        current = Path(target_var.get().strip() or str(Path.home() / "Downloads"))
        init_dir = str(current if current.exists() else (Path.home() / "Downloads"))
        chosen = filedialog.askdirectory(
            title="Select PDF Output Folder" if is_local else "Select Output Folder",
            initialdir=init_dir,
            mustexist=True,
            parent=self,
        )
        if chosen:
            target_var.set(chosen)
            if not is_local and self.same_folder_var.get():
                self.pdf_dir_var.set(chosen)
            self._save_config()

    def _browse_pdf_dir(self) -> None:
        current = Path(self.pdf_dir_var.get().strip() or self.video_dir_var.get().strip())
        init_dir = str(current if current.exists() else (Path.home() / "Downloads"))
        chosen = filedialog.askdirectory(
            title="Select PDF Output Folder",
            initialdir=init_dir,
            mustexist=True,
            parent=self,
        )
        if chosen:
            self.pdf_dir_var.set(chosen)
            self._save_config()

    def _open_output_folder(self) -> None:
        if self.last_pdf_path and self.last_pdf_path.parent.exists():
            os.startfile(str(self.last_pdf_path.parent))  # type: ignore[attr-defined]
            return
        if self.source_mode_var.get() == "local":
            folder = Path(self.local_pdf_dir_var.get().strip() or self.local_browse_dir)
        elif self.same_folder_var.get():
            folder = Path(self.video_dir_var.get().strip())
        else:
            folder = Path(self.pdf_dir_var.get().strip() or self.video_dir_var.get().strip())
        if folder.exists():
            os.startfile(str(folder))  # type: ignore[attr-defined]

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, text.rstrip() + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _set_controls_enabled(self, enabled: bool) -> None:
        state = tk.NORMAL if enabled else tk.DISABLED
        combo_state = "readonly" if enabled else tk.DISABLED

        self.rb_zoom.configure(state=state)
        self.rb_local.configure(state=state)
        self.url_entry.configure(state=state)
        self.paste_url_btn.configure(state=state)
        self.clear_url_btn.configure(state=state)
        self.local_file_entry.configure(state=state)
        self.browse_file_btn.configure(state=state)
        self.clear_local_btn.configure(state=state)
        self.name_entry.configure(state=state)
        self.paste_name_btn.configure(state=state)
        self.clear_name_btn.configure(state=state)
        self.slides_entry.configure(state=state)
        self.browse_slides_btn.configure(state=state)
        self.video_dir_entry.configure(state=state)
        self.browse_dir1_btn.configure(state=state)
        self.method_combo.configure(state=combo_state)
        self.llm_combo.configure(state=combo_state)
        self.profile_combo.configure(state=combo_state)
        self.cam_filter_combo.configure(state=combo_state)
        self.start_btn.configure(state=state)

        if enabled:
            self._on_source_mode_changed()
            if self.source_mode_var.get() == "zoom":
                self.video_q_combo.configure(state="readonly")
                self.audio_q_combo.configure(state="readonly")
            self._on_method_changed()
            self._on_llm_provider_changed()
        else:
            self.model_combo.configure(state=tk.DISABLED)
            self.lang_combo.configure(state=tk.DISABLED)
            self.llm_key_entry.configure(state=tk.DISABLED)
            self.get_llm_key_btn.configure(state=tk.DISABLED)
            self.paste_llm_key_btn.configure(state=tk.DISABLED)
            self.clear_llm_key_btn.configure(state=tk.DISABLED)
            self.same_folder_chk.configure(state=tk.DISABLED)
            self.pdf_dir_entry.configure(state=tk.DISABLED)
            self.browse_dir2_btn.configure(state=tk.DISABLED)
            self.video_q_combo.configure(state=tk.DISABLED)
            self.audio_q_combo.configure(state=tk.DISABLED)

    def _start_pipeline(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            return

        source_mode = self.source_mode_var.get()
        zoom_url = self.url_var.get().strip()
        local_video_str = self.local_file_var.get().strip()
        slides_raw = self.slides_file_var.get().strip()

        if source_mode == "zoom":
            parsed = urlparse(zoom_url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                messagebox.showerror("Invalid URL", "Please enter a valid Zoom recording link.", parent=self)
                return
        else:
            local_p = Path(local_video_str).expanduser() if local_video_str else None
            if local_p is None or not local_p.is_file():
                messagebox.showerror("Missing Video", "Please select an existing video file on your PC.", parent=self)
                return
            resolved_local = local_p.resolve()
            self.local_file_var.set(str(resolved_local))
            self.local_browse_dir = str(resolved_local.parent)
            if self.local_same_folder_var.get():
                self.local_pdf_dir_var.set(str(resolved_local.parent))

        slides_file_path: Optional[Path] = None
        if slides_raw:
            cand_slides = Path(slides_raw).expanduser()
            if not cand_slides.is_file():
                messagebox.showerror(
                    "Missing Slides File",
                    f"The selected slides/notes file does not exist:\n{cand_slides}",
                    parent=self,
                )
                return
            slides_file_path = cand_slides.resolve()
            self.slides_file_var.set(str(slides_file_path))

        if source_mode == "local":
            local_pdf_raw = self.local_pdf_dir_var.get().strip()
            if not local_pdf_raw:
                messagebox.showerror("Missing Folder", "Please select a PDF output folder.", parent=self)
                return
            pdf_target_dir = Path(local_pdf_raw).expanduser().resolve()
            video_target_dir = pdf_target_dir
        else:
            dir1_raw = self.video_dir_var.get().strip()
            if not dir1_raw:
                messagebox.showerror("Missing Folder", "Please select an output folder.", parent=self)
                return
            video_target_dir = Path(dir1_raw).expanduser().resolve()

            if not self.same_folder_var.get():
                dir2_raw = self.pdf_dir_var.get().strip()
                if not dir2_raw:
                    messagebox.showerror("Missing PDF Folder", "Please select a PDF output folder.", parent=self)
                    return
                pdf_target_dir = Path(dir2_raw).expanduser().resolve()
            else:
                pdf_target_dir = video_target_dir

        self._save_config()

        method_code = self._get_method_code()
        custom_name_raw = self.lecture_name_var.get().strip()
        model_name = WHISPER_MODELS[self.model_var.get()]
        lang_code = None if method_code == "vtt" else LANGUAGE_OPTIONS[self.lang_var.get()]
        profile_cfg = GPU_PROFILES[self.profile_var.get()]
        video_q_cfg = VIDEO_QUALITY_PROFILES[self.video_q_var.get()]
        audio_q_cfg = AUDIO_QUALITY_PROFILES[self.audio_q_var.get()]
        cam_filter_level = self._get_camera_filter_level()
        llm_cfg = self._get_llm_provider_cfg()
        llm_api_key = self.llm_api_key_var.get().strip()

        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state=tk.DISABLED)

        self._progress_var.set(2)
        self.status_var.set(
            "Intercepting Zoom recording in background..." if source_mode == "zoom" else "Preparing local video transcription..."
        )
        self._set_controls_enabled(False)

        self.worker_thread = threading.Thread(
            target=runner.run_pipeline,
            args=(
                source_mode,
                method_code,
                zoom_url,
                local_video_str,
                custom_name_raw,
                slides_file_path,
                video_target_dir,
                pdf_target_dir,
                model_name,
                lang_code,
                profile_cfg,
                video_q_cfg,
                audio_q_cfg,
                cam_filter_level,
                llm_cfg,
                llm_api_key,
            ),
            kwargs={
                "emit": self._emit,
                "is_cancelled": lambda: self._closing,
            },
            daemon=True,
        )
        self.worker_thread.start()

    def _poll_queue(self) -> None:
        if self._closing:
            return
        try:
            for _ in range(100):
                kind, payload = self.log_queue.get_nowait()
                if kind == "log":
                    self._append_log(payload)
                    if "Final PDF" in payload:
                        try:
                            tail = payload.split("Final PDF", 1)[1]
                            if ":" in tail:
                                path_str = tail.split(":", 1)[1].strip()
                                if path_str.lower().endswith(".pdf"):
                                    self.last_pdf_path = Path(path_str)
                        except Exception:
                            pass
                elif kind == "status":
                    self.status_var.set(payload)
                elif kind == "progress":
                    self._progress_var.set(float(payload))
                elif kind == "done":
                    self._progress_var.set(100)
                    self.status_var.set("Completed successfully.")
                    self._set_controls_enabled(True)
                    messagebox.showinfo("Completed", payload, parent=self)
                elif kind == "error":
                    self.status_var.set("Error occurred. Check log below.")
                    self._set_controls_enabled(True)
                    messagebox.showerror("Pipeline Error", payload, parent=self)
        except queue.Empty:
            pass
        self.after(120, self._poll_queue)

    def _emit(self, kind: str, payload: str) -> None:
        if self._closing:
            return
        self.log_queue.put((kind, payload))


def launch_gui() -> None:
    _enable_windows_dpi_awareness()
    app = ZoomPipelineApp()
    app.mainloop()