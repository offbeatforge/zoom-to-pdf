# -*- mode: python ; coding: utf-8 -*-
# PyInstaller build specification for Zoom to PDF (Zoom2PDF.exe, onedir).

from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)
from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo,
    StringFileInfo,
    StringStruct,
    StringTable,
    VarFileInfo,
    VarStruct,
    VSVersionInfo,
)

PROJECT_ROOT = Path(SPECPATH).resolve()

# --- Data files (read-only assets; NEVER include api_keys.dpapi or gui_settings.json) ---
datas = [
    (str(PROJECT_ROOT / "assets"), "assets"),
]
binaries = []


def _safe_collect_data(pkg: str, **kwargs) -> None:
    try:
        datas.extend(collect_data_files(pkg, **kwargs))
    except Exception:
        pass


def _safe_collect_bins(pkg: str) -> None:
    try:
        binaries.extend(collect_dynamic_libs(pkg))
    except Exception:
        pass


_safe_collect_data("faster_whisper")
_safe_collect_data("playwright")
_safe_collect_data("fpdf")
_safe_collect_data("certifi")
_safe_collect_bins("ctranslate2")
_safe_collect_bins("onnxruntime")
_safe_collect_bins("av")
_safe_collect_bins("fitz")
_safe_collect_bins("pymupdf")

# OpenCV Haar cascades for webcam filtering
try:
    import cv2

    haar_dir = Path(cv2.data.haarcascades)
    if haar_dir.is_dir():
        datas.append((str(haar_dir), "cv2/data"))
except Exception:
    pass

# Optional NVIDIA CUDA runtime DLLs (cublas, cudnn, etc.) from site-packages/nvidia
try:
    import site

    seen_dlls = set()
    for sp in site.getsitepackages():
        nvidia_root = Path(sp) / "nvidia"
        if not nvidia_root.is_dir():
            continue
        for dll in nvidia_root.glob("*/bin/*.dll"):
            rel_parent = dll.parent.relative_to(Path(sp))
            key = str(dll.resolve()).lower()
            if key not in seen_dlls:
                seen_dlls.add(key)
                binaries.append((str(dll), str(rel_parent)))
except Exception:
    pass

# --- Hidden imports (required due to lazy imports inside functions) ---
hiddenimports = [
    "lecture_pipeline.app_gui",
    "lecture_pipeline.cli",
    "lecture_pipeline.config",
    "lecture_pipeline.cuda_env",
    "lecture_pipeline.llm_postprocessor",
    "lecture_pipeline.media_utils",
    "lecture_pipeline.models",
    "lecture_pipeline.pdf_builder",
    "lecture_pipeline.runner",
    "lecture_pipeline.settings_store",
    "lecture_pipeline.slide_extractor",
    "lecture_pipeline.slides_context",
    "lecture_pipeline.updater",
    "lecture_pipeline.version",
    "lecture_pipeline.vtt_processor",
    "lecture_pipeline.whisper_engine",
    "lecture_pipeline.zoom_capture",
    "playwright",
    "playwright.sync_api",
    "faster_whisper",
    "ctranslate2",
    "onnxruntime",
    "tokenizers",
    "huggingface_hub",
    "av",
    "cv2",
    "numpy",
    "fitz",
    "pymupdf",
    "fpdf",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageFont",
    "PIL.ImageTk",
    "pptx",
    "docx",
    "lxml",
    "lxml.etree",
    "lxml._elementpath",
]

for _pkg in ("playwright", "faster_whisper", "fpdf", "pptx", "docx"):
    try:
        hiddenimports.extend(collect_submodules(_pkg))
    except Exception:
        pass

hiddenimports = sorted(set(hiddenimports))

# --- Windows EXE File Properties (Version Info) ---
version_info = VSVersionInfo(
    ffi=FixedFileInfo(
        filevers=(1, 0, 0, 0),
        prodvers=(1, 0, 0, 0),
        mask=0x3F,
        flags=0x0,
        OS=0x40004,
        fileType=0x1,
        subtype=0x0,
        date=(0, 0),
    ),
    kids=[
        StringFileInfo(
            [
                StringTable(
                    "040904B0",
                    [
                        StringStruct("CompanyName", "Offbeat Forge"),
                        StringStruct("FileDescription", "Zoom to PDF — Lecture Recording to Structured PDF"),
                        StringStruct("FileVersion", "1.0.0.0"),
                        StringStruct("InternalName", "Zoom2PDF"),
                        StringStruct("LegalCopyright", "Copyright (c) 2026 Evgeny Traper (Offbeat Forge)"),
                        StringStruct("OriginalFilename", "Zoom2PDF.exe"),
                        StringStruct("ProductName", "Zoom to PDF"),
                        StringStruct("ProductVersion", "1.0.0"),
                    ],
                )
            ]
        ),
        VarFileInfo([VarStruct("Translation", [1033, 1200])]),
    ],
)

a = Analysis(
    [str(PROJECT_ROOT / "zoom_lecture_pipeline.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "pytest",
        "IPython",
        "matplotlib",
        "scipy",
        "pandas",
        "tkinter.test",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Zoom2PDF",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(PROJECT_ROOT / "assets" / "app_icon.ico"),
    version=version_info,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Zoom2PDF",
)
