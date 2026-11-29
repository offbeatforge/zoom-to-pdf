#!/usr/bin/env python3
"""
Universal entrypoint for Zoom & local lecture transcription.
- GUI mode (default):  launches the Tkinter desktop application.
- Worker CLI mode:     runs the transcription pipeline headless
                       (activated by the internal `--worker-cli` flag,
                        used by lecture_pipeline.runner under PyInstaller `sys.frozen`).

Heavy libraries (faster-whisper, cv2, numpy, pymupdf, playwright) are NOT
imported at GUI startup — only when the worker CLI is actually invoked.
"""

from __future__ import annotations

import sys

_WORKER_FLAG = "--worker-cli"


def _configure_utf8_stdio() -> None:
    """Force UTF-8 on stdout/stderr (PyInstaller binaries ignore PYTHONUTF8/PYTHONIOENCODING)."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _strip_worker_flag(argv: list[str]) -> list[str]:
    """Remove the internal --worker-cli marker from argv so argparse sees only real CLI args."""
    out: list[str] = []
    for arg in argv:
        if arg == _WORKER_FLAG:
            continue
        out.append(arg)
    return out


def _run_gui() -> None:
    from lecture_pipeline.app_gui import launch_gui

    launch_gui()


def _run_worker_cli() -> None:
    _configure_utf8_stdio()
    # Rewrite sys.argv so lecture_pipeline.cli.parse_args() sees the expected arguments.
    sys.argv = [sys.argv[0], *_strip_worker_flag(sys.argv[1:])]
    from lecture_pipeline.cli import main

    main()


def main() -> None:
    if _WORKER_FLAG in sys.argv[1:]:
        _run_worker_cli()
    else:
        _run_gui()


if __name__ == "__main__":
    main()
