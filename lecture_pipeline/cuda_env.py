"""Windows NVIDIA CUDA DLL path registration before CTranslate2 / Whisper import."""

from __future__ import annotations

import os
import site
import sys
from pathlib import Path
from typing import List


def register_cuda_dlls() -> None:
    """Register pip/uv-installed NVIDIA CUDA DLL directories on Windows before importing ctranslate2."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if sys.platform != "win32":
        return

    candidate_roots = []
    for sp in site.getsitepackages():
        candidate_roots.append(Path(sp) / "nvidia")
    candidate_roots.append(Path(sys.prefix) / "Lib" / "site-packages" / "nvidia")
    if getattr(sys, "frozen", False):
        candidate_roots.append(Path(sys.executable).resolve().parent / "nvidia")

    seen = set()
    dll_dirs: List[str] = []
    for root in candidate_roots:
        if not root.exists():
            continue
        for bin_dir in root.glob("*/bin"):
            resolved = str(bin_dir.resolve())
            if resolved not in seen and bin_dir.is_dir():
                seen.add(resolved)
                dll_dirs.append(resolved)
                try:
                    os.add_dll_directory(resolved)
                except OSError:
                    pass

    if dll_dirs:
        current_path = os.environ.get("PATH", "")
        os.environ["PATH"] = os.pathsep.join(dll_dirs) + os.pathsep + current_path
