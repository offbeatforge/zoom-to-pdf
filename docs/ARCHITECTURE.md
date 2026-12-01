# Architecture — Zoom to PDF

This document describes the technical architecture, module responsibilities, data flow, security model, and build/release pipeline of **Zoom to PDF** (`offbeatforge/zoom-to-pdf`, GNU AGPL-3.0).

---

## 1. High-Level Overview

**Zoom to PDF** is a Windows desktop application (with a full CLI backend) that converts shared Zoom cloud recordings or local lecture videos into structured A4 PDF study notes containing extracted slides/keyframes and timestamped, multi-speaker transcripts.

### Core Tech Stack
* **Runtime & Packaging:** Python (`.python-version`), managed via `uv` (`pyproject.toml`, `uv.lock`), frozen with PyInstaller (`--onedir`, `Zoom2PDF.spec`) and packaged with Inno Setup 6 (`Zoom2PDF.iss`).
* **Desktop GUI:** Tkinter (`lecture_pipeline/app_gui.py`) with Windows DPI awareness and custom widgets.
* **Zoom Capture:** Headless managed Chrome profile via Playwright (`lecture_pipeline/zoom_capture.py`) and `curl` for media download.
* **Speech-to-Text & Alignment:** `faster-whisper` / CTranslate2 with NVIDIA CUDA GPU acceleration and CPU fallback (`lecture_pipeline/whisper_engine.py`, `lecture_pipeline/cuda_env.py`), plus Zoom WebVTT parsing and Hybrid VTT+Whisper alignment (`lecture_pipeline/vtt_processor.py`).
* **Optional LLM Proofreading:** Google Gemini, Groq, and OpenRouter REST APIs (`lecture_pipeline/llm_postprocessor.py`).
* **Computer Vision & Slides:** FFmpeg (with NVDEC hardware acceleration), OpenCV (`dHash`, face cascades, motion/layout analysis), Pillow, and `.pptx` / `.docx` extraction & rendering (`lecture_pipeline/slide_extractor.py`, `lecture_pipeline/slides_context.py`).
* **PDF Generation:** `fpdf2` with Unicode system fonts and BiDi (Hebrew/RTL) speaker formatting (`lecture_pipeline/pdf_builder.py`).
* **Security & Updates:** Per-user Windows DPAPI key vault (`lecture_pipeline/settings_store.py`) and GitHub Releases updater with SHA-256 verification (`lecture_pipeline/updater.py`).

---

## 2. Repository Structure

```text
Zoom to PDF/
├── .github/
│   ├── FUNDING.yml                 # GitHub Sponsor button configuration
│   └── workflows/build.yml         # Automated Windows release build (uv + PyInstaller + Inno Setup)
├── assets/                         # App icons, GUI icons, background, README screenshots
├── docs/
│   └── ARCHITECTURE.md             # This document
├── lecture_pipeline/               # Core application package
│   ├── __init__.py
│   ├── app_gui.py                  # Tkinter desktop GUI
│   ├── cli.py                      # CLI argument parsing & pipeline orchestration
│   ├── config.py                   # Paths, constants, presets, camera filter modes
│   ├── cuda_env.py                 # Windows NVIDIA CUDA DLL path registration
│   ├── llm_postprocessor.py        # Gemini / Groq / OpenRouter transcript proofreading
│   ├── media_utils.py              # Filenames, dates, FFmpeg audio extraction, video I/O
│   ├── models.py                   # Shared dataclasses (TranscriptSegment, Keyframe, etc.)
│   ├── pdf_builder.py              # A4 PDF layout, branding, BiDi speaker tags, keyframes
│   ├── runner.py                   # Subprocess & worker-thread orchestration for GUI
│   ├── settings_store.py           # gui_settings.json & Windows DPAPI API key vault
│   ├── slide_extractor.py          # Keyframe extraction, dHash dedup, webcam filtering
│   ├── slides_context.py           # .pptx/.docx text/glossary & high-res slide replacement
│   ├── updater.py                  # GitHub Releases check, SHA-256 verification, installer launch
│   ├── version.py                  # App metadata (APP_NAME, __version__, URLs)
│   ├── vtt_processor.py            # WebVTT parsing, Hebrew BiDi fix, VTT+Whisper alignment
│   ├── whisper_engine.py           # Local faster-whisper transcription engine
│   └── zoom_capture.py             # Headless Chrome Zoom recording & VTT capture
├── build_exe.py                    # Generates Zoom2PDF.spec and runs PyInstaller (--onedir)
├── build_installer.py              # Generates Zoom2PDF.iss, compiles installer & SHA256SUMS.txt
├── test_key_security.py            # Unit tests for DPAPI vault, migration, and secret masking
├── zoom_lecture_pipeline.py        # Universal entrypoint (GUI default / --worker-cli subprocess)
├── pyproject.toml / uv.lock        # Dependency specification and lockfile
├── CHANGELOG.md / README.md / LICENSE
└── Zoom2PDF.spec / Zoom2PDF.iss    # Generated build descriptors
```

---

## 3. Module Map

| Module | Responsibility | Key Entrypoints / Classes |
| :--- | :--- | :--- |
| `zoom_lecture_pipeline.py` | Universal entrypoint: configures UTF-8 stdio and dispatches either GUI or worker CLI mode. | `main()`, `_run_gui()`, `_run_worker_cli()` |
| `lecture_pipeline/app_gui.py` | Tkinter desktop interface, DPI scaling, tooltips, progress bar, settings & update dialogs. | `ZoomPipelineApp`, `launch_gui()` |
| `lecture_pipeline/runner.py` | Bridges GUI and CLI by spawning and managing the worker subprocess (`--worker-cli`). | `run_pipeline()`, `run_transcriber()`, `terminate_active_process()` |
| `lecture_pipeline/cli.py` | End-to-end CLI pipeline orchestrator for Zoom links and local videos. | `parse_args()`, `main()` |
| `lecture_pipeline/config.py` | Resolves project/resource/writable roots (source vs. frozen `.exe`), presets, browser profile dir. | `get_resource_root()`, `get_writable_root()`, `camera_filter_level_to_mode()` |
| `lecture_pipeline/models.py` | Shared immutable/structured data models passed between pipeline stages. | `WordTimestamp`, `TranscriptSegment`, `VttCue`, `Keyframe`, `FrameFeatures` |
| `lecture_pipeline/zoom_capture.py` | Headless Chrome session to capture Zoom `.mp4` stream URLs, topic metadata, and WebVTT captions. | `capture_zoom_assets()`, `download_mp4_with_curl()`, `finalize_output_video()` |
| `lecture_pipeline/media_utils.py` | Filename sanitization, Zoom title cleanup, lecture date resolution, FFmpeg WAV extraction. | `extract_clean_title()`, `resolve_lecture_datetime()`, `extract_audio()` |
| `lecture_pipeline/cuda_env.py` | Registers Windows NVIDIA CUDA DLL directories before CTranslate2/Whisper imports. | `register_cuda_dlls()` |
| `lecture_pipeline/whisper_engine.py` | Runs `faster-whisper` (`large-v3` default) on CUDA GPU with automatic CPU fallback. | `transcribe_audio()` |
| `lecture_pipeline/vtt_processor.py` | Parses Zoom WebVTT, fixes reversed Hebrew speaker names, aligns Whisper words with VTT speakers. | `parse_vtt_cues()`, `fix_reversed_hebrew_speaker()`, `align_whisper_with_vtt_speakers()` |
| `lecture_pipeline/slides_context.py` | Extracts `.pptx`/`.docx` text & Whisper prompts; renders slides (PowerPoint COM, LibreOffice, or pure-Python XML fallback) to upgrade video keyframes. | `extract_presentation_context()`, `build_whisper_initial_prompt()`, `replace_keyframes_with_pptx_slides()` |
| `lecture_pipeline/slide_extractor.py` | Detects slide transitions via NVDEC/OpenCV, filters Zoom webcam layouts & black/player frames, deduplicates via dHash. | `extract_keyframes()`, `classify_junk_camera_frame()`, `extract_frame_features()` |
| `lecture_pipeline/llm_postprocessor.py` | Optional transcript proofreading via Gemini, Groq, or OpenRouter with slide glossary & safety guards. | `proofread_transcript_with_llm()`, `validate_api_key_live()` |
| `lecture_pipeline/pdf_builder.py` | Assembles A4 PDF with gradient header, metadata table, Privacy Notice banner, keyframes, and BiDi transcript. | `LecturePDF`, `build_pdf()`, `group_segments_into_paragraphs()` |
| `lecture_pipeline/settings_store.py` | Persists GUI preferences (`gui_settings.json`) and encrypts/decrypts LLM API keys via Windows DPAPI. | `load_settings()`, `save_settings()`, `get_api_key()`, `set_api_key()`, `mask_secret()` |
| `lecture_pipeline/updater.py` | Checks GitHub Releases API, verifies downloaded installer against `SHA256SUMS.txt`, launches Inno Setup. | `check_for_updates()`, `download_and_verify_installer()`, `launch_installer()` |
| `lecture_pipeline/version.py` | Single source of truth for `APP_NAME`, `__version__`, `APP_AUTHOR`, `GITHUB_URL`, `DONATE_URL`. | Module constants |

---

## 4. End-to-End Data Flow

1. **Launch & Dispatch:**
   * Running `Zoom2PDF.exe` (or `zoom_lecture_pipeline.py`) without `--worker-cli` launches `app_gui.launch_gui()`.
   * When the user starts a job, `runner.run_pipeline()` spawns a child process (`--worker-cli`) executing `cli.main()` so the GUI stays responsive and can cleanly terminate the job (`terminate_active_process()`).
2. **Input Acquisition:**
   * **Zoom Cloud URL:** `zoom_capture.capture_zoom_assets()` opens the link in a headless managed Chrome context, extracts metadata, WebVTT captions (if available), and downloads the video via `curl`.
   * **Local Video:** Uses the provided `.mp4`/`.mkv`/`.mov`/`.webm`/`.avi` directly and resolves title/date via `media_utils.py`.
3. **Companion Slides Context (Optional `.pptx` / `.docx`):**
   * `slides_context.extract_presentation_context()` extracts slide text, speaker notes, and domain terms to build a Whisper `initial_prompt` (`build_whisper_initial_prompt()`).
4. **Transcription (3 Modes):**
   * **Zoom Cloud:** Parses captured WebVTT directly (`vtt_processor.parse_vtt_transcript()`).
   * **Local Whisper:** Extracts WAV audio (`media_utils.extract_audio()`), registers CUDA DLLs (`cuda_env.register_cuda_dlls()`), and runs `whisper_engine.transcribe_audio()`. If Zoom VTT is also present, `vtt_processor.align_whisper_with_vtt_speakers()` maps speaker labels onto Whisper segments.
   * **Hybrid (Whisper + LLM):** Runs Local Whisper followed by `llm_postprocessor.proofread_transcript_with_llm()` using the slide glossary and visual slide terms.
5. **Keyframe Extraction & Slide Upgrade:**
   * `slide_extractor.extract_keyframes()` samples frames (NVDEC/OpenCV), filters out Zoom webcam grids/PiP overlays/blank frames (`Off` / `Balanced` / `Strict`), and deduplicates via `dHash`.
   * If a `.pptx` file is attached, `slides_context.replace_keyframes_with_pptx_slides()` renders original slides (PowerPoint COM → LibreOffice → pure-Python XML fallback) and replaces matched video frames with crisp originals.
6. **PDF Assembly:**
   * `pdf_builder.build_pdf()` groups segments into paragraphs, resolves Unicode fonts, and renders the final A4 PDF (gradient header banner, metadata table with clickable source URL, Privacy Notice banner, indexed full-width keyframes, and timestamped multi-speaker transcript).

---

## 5. Security, Privacy & Local Data

* **Windows DPAPI Key Vault (`settings_store.py`):** LLM API keys (Gemini, Groq, OpenRouter) are encrypted per-user using Win32 `CryptProtectData` / `CryptUnprotectData` and stored locally in `api_keys.dpapi`. Keys are never written to `gui_settings.json` or logs (`mask_secret()`).
* **Unit Tests:** `test_key_security.py` verifies DPAPI round-trip encryption, legacy plaintext migration, provider isolation, and secret masking.
* **Update Integrity (`updater.py`):** Before launching a downloaded Inno Setup installer from GitHub Releases, the updater parses `SHA256SUMS.txt` and verifies the file's SHA-256 hash.
* **Git Exclusions (`.gitignore`):** Local runtime artifacts (`api_keys.dpapi`, `gui_settings.json`, `Zoom2PDF_Demo_Lecture.pdf`, `.venv/`, `dist/`, `build/`, `release/`) are strictly excluded from version control.

---

## 6. Build, Test & CI/CD Invariants

### Local Development & Testing (Windows `cmd`)
Always invoke the project virtual environment directly via `.venv\Scripts\python.exe`:

```cmd
uv sync --no-install-project
.venv\Scripts\python.exe -m unittest test_key_security.py
.venv\Scripts\python.exe zoom_lecture_pipeline.py
```

### Packaging & Release Build
1. **Executable (`build_exe.py`):** Generates `Zoom2PDF.spec` and builds `dist\Zoom2PDF\Zoom2PDF.exe` via PyInstaller (`--onedir`).
2. **Installer (`build_installer.py`):** Reads metadata from `lecture_pipeline/version.py`, renders `Zoom2PDF.iss`, compiles `release\Zoom2PDF_Setup_<version>.exe` via Inno Setup 6 (`ISCC.exe`), and generates `release\SHA256SUMS.txt`.

### GitHub Actions CI/CD (`.github/workflows/build.yml`)
* Runs on `windows-latest` using `setup-uv` and `uv sync --no-install-project`.
* Executes `.venv\Scripts\python.exe build_exe.py` and `.venv\Scripts\python.exe build_installer.py`.
* **Future SignPath Integration (CI-2):** Once approved by SignPath Foundation, code signing will be inserted right after `build_exe.py` (for `Zoom2PDF.exe`) and after `build_installer.py` (for `Zoom2PDF_Setup_*.exe`), followed by recalculating `release\SHA256SUMS.txt` on the signed installer.