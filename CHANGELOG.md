# Changelog

All notable changes to **Zoom to PDF** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Windows Defender SmartScreen bypass instructions and `SHA256SUMS.txt` verification guide (`certutil` / PowerShell) in `README.md`.
- Five anonymized `.png` showcase screenshots in `assets/screenshots/` (main GUI window, two demo PDF pages, and two zoomed-in excerpts) embedded in `README.md` (`27f7e89`).

### Changed
- Aligned local `Zoom2PDF_Demo_Lecture.pdf` with the `v1.0.0` PDF layout (gradient header, metadata table, Privacy Notice banner, full-width slides, and BiDi speaker formatting) and excluded it from version control via `.gitignore` (`d29166f`).

## [1.0.0] - 2026-11-30

Initial public open-source release of **Zoom to PDF** (`Zoom2PDF.exe`) by **Offbeat Forge (Evgeny Traper)** under the **GNU AGPL-3.0** license (`0b92216`).

### Added
- **Zoom & Local Video Support:** Download and process shared Zoom cloud recording links or convert local lecture videos (`.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`).
- **Companion Slides & Notes (`.pptx` / `.docx`):** Extract domain-specific terms to improve speech recognition accuracy and automatically upgrade extracted video frames with crisp original slides (via native PowerPoint/LibreOffice rendering or built-in pure-Python XML fallback).
- **Three Processing Modes:**
  - *Zoom Cloud:* Fast extraction of existing Zoom VTT captions.
  - *Local Whisper:* Offline transcription powered by `faster-whisper` (`large-v3` default) with NVIDIA CUDA GPU acceleration and automatic CPU fallback.
  - *Hybrid (Whisper + LLM):* Local Whisper transcription paired with AI proofreading and cleanup via Google Gemini, Groq, or OpenRouter.
- **Smart Keyframe Extraction:** Slide-transition detection, Zoom participant webcam layout filtering (*Off* / *Balanced* / *Strict*), embedded video animation filtering, and frame deduplication.
- **Structured A4 PDF Output:** Clean study notes featuring a gradient header, session metadata table, clickable source URL, Privacy Notice banner, indexed full-width keyframes, and multi-speaker timestamped transcripts with bidirectional (BiDi / Hebrew) speaker name support.
- **Local Privacy & Key Security:** Per-user Windows DPAPI encryption for stored LLM API keys (`test_key_security.py`).
- **Windows Packaging & CI/CD:** Standalone PyInstaller (`--onedir`) build (`build_exe.py`), Inno Setup 6 Windows installer (`Zoom2PDF_Setup_1.0.0.exe`), `SHA256SUMS.txt` integrity manifest, and automated GitHub Actions release workflow (`.github/workflows/build.yml`).
- **Project Infrastructure:** Open-source repository `offbeatforge/zoom-to-pdf`, `LICENSE` (GNU AGPL-3.0), `.github/FUNDING.yml`, and support hub at `https://offbeatforge.github.io/support/`.

[Unreleased]: https://github.com/offbeatforge/zoom-to-pdf/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/offbeatforge/zoom-to-pdf/releases/tag/v1.0.0