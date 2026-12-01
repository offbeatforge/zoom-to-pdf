# Zoom to PDF

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Platform: Windows](https://img.shields.io/badge/Platform-Windows-0078D6.svg)](#quick-start)
[![Studio: Offbeat Forge](https://img.shields.io/badge/By-Offbeat_Forge-ff6b2b.svg)](https://github.com/offbeatforge)

**Zoom to PDF** (`Zoom2PDF.exe`) is a free Windows desktop utility that turns Zoom cloud recordings and local lecture videos into structured, searchable A4 PDF study notes with extracted slides and timestamped transcripts.

Built by **Offbeat Forge (Evgeny Traper)**.

<!-- ZOOM2PDF_GUI_SCREENSHOT_START -->
<p align="center">
  <img src="assets/screenshots/gui_main_window.png" alt="Zoom to PDF v1.0.0 main window" width="760" />
</p>
<!-- ZOOM2PDF_GUI_SCREENSHOT_END -->

---

## Key Features

- **Zoom Links & Local Videos:** Download and process shared Zoom recording URLs or convert local lecture videos (`.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`).
- **Companion Slides & Notes (`.pptx` / `.docx`):** Attach a lecture presentation to extract domain terms for accurate speech recognition and automatically upgrade video screenshots with crisp original slides.
- **Three Processing Modes:**
  - **Zoom Cloud:** Fast extraction of existing Zoom VTT captions.
  - **Local Whisper:** Offline transcription powered by `faster-whisper` (`large-v3` default) with NVIDIA CUDA GPU acceleration and automatic CPU fallback.
  - **Hybrid (Whisper + LLM):** Combines local Whisper transcription with AI proofreading and cleanup via **Google Gemini**, **Groq**, or **OpenRouter**.
- **Smart Keyframe Extraction:** Detects slide transitions, filters out Zoom participant webcam layouts (**Off** / **Balanced** / **Strict** modes) and embedded video animations, and deduplicates frames.
- **Structured A4 PDF Output:** Produces a clean PDF featuring a session metadata table, clickable source URL, indexed keyframes, and readable multi-speaker transcripts (including bidirectional/Hebrew speaker name support).
- **Local Privacy:** Media processing runs locally on your PC, and saved LLM API keys are encrypted per-user via Windows DPAPI.

---

<!-- ZOOM2PDF_SAMPLE_PDF_START -->
## Sample PDF Output

Generated from a sample lecture (*Introduction to Machine Learning — Lecture 03*) using **Hybrid mode** (`Whisper large-v3` + `Gemini` proofreading + matched `.pptx` slides):

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="assets/screenshots/pdf_page_1_overview.png" alt="Sample PDF Page 1 — Header, Metadata Table, Privacy Notice, Slide 1 & Transcript" width="100%" /><br />
      <sub><b>Page 1:</b> Gradient header, session metadata table, privacy notice, Slide 1, and timestamped transcript</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="assets/screenshots/pdf_page_2_slides_bidi.png" alt="Sample PDF Page 2 — Slide 2, BiDi Hebrew/English Speakers & Discussion Divider" width="100%" /><br />
      <sub><b>Page 2:</b> Slide 2, bidirectional Hebrew/English speaker turns, and camera-only discussion divider</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>View close-up detail crops (metadata header &amp; BiDi discussion block)</b></summary>
<br />
<p align="center">
  <img src="assets/screenshots/pdf_header_metadata_crop.png" alt="Close-up of PDF header, metadata table, privacy notice, and first slide frame" width="820" /><br />
  <sub>Session metadata table with clickable Zoom recording link, privacy notice banner, and full-width slide frame</sub>
</p>
<p align="center">
  <img src="assets/screenshots/pdf_bidi_divider_crop.png" alt="Close-up of bidirectional Hebrew/English speaker names and Discussion / Camera Only divider" width="820" /><br />
  <sub>Automatic RTL alignment for Hebrew speaker names alongside English transcript and camera-only discussion divider</sub>
</p>
</details>

---
<!-- ZOOM2PDF_SAMPLE_PDF_END -->

## Quick Start

1. Download the latest **`Zoom2PDF.exe`** from [**Releases**](https://github.com/offbeatforge/zoom-to-pdf/releases).
2. Make sure [**FFmpeg**](https://ffmpeg.org/download.html) (`ffmpeg` and `ffprobe`) is installed and available in your Windows `PATH`.
3. Run `Zoom2PDF.exe`, choose **Zoom link** or **Local video**, pick a processing mode, and click **Generate PDF**.

---

### Windows SmartScreen & SHA-256 Verification

Because `Zoom2PDF_Setup_*.exe` is not yet signed with a commercial code-signing certificate, Windows Defender SmartScreen may display a **"Windows protected your PC"** warning on first launch. The application is completely open-source under **GNU AGPL-3.0** and built directly from this repository via GitHub Actions.

- **Bypassing SmartScreen:** Click **More info** in the warning dialog, then click **Run anyway**.
- **Verifying file integrity (SHA-256):** Download `SHA256SUMS.txt` from the same [GitHub Release](https://github.com/offbeatforge/zoom-to-pdf/releases) and verify the installer hash in Windows Command Prompt (`cmd`) or PowerShell before running it:

```cmd
certutil -hashfile Zoom2PDF_Setup_1.0.0.exe SHA256
```

```powershell
Get-FileHash .\Zoom2PDF_Setup_1.0.0.exe -Algorithm SHA256
```

Confirm that the printed SHA-256 string matches the corresponding line in `SHA256SUMS.txt`.

### Optional System Enhancements

- **GPU Acceleration:** An NVIDIA GPU with CUDA libraries significantly speeds up `faster-whisper` transcription and video frame decoding.
- **Native `.pptx` Rendering:** If Microsoft PowerPoint or LibreOffice is installed on your machine, `.pptx` slides are rendered natively at full fidelity (otherwise, a built-in pure-Python XML renderer is used automatically).

---

## Running from Source

### Prerequisites

- **Windows 10/11 (64-bit)**
- [**uv**](https://docs.astral.sh/uv/) (Python package & environment manager)
- [**FFmpeg**](https://ffmpeg.org/download.html) (`ffmpeg` and `ffprobe` available in `PATH`)

### Setup & Launch (`cmd`)

```cmd
git clone [https://github.com/offbeatforge/zoom-to-pdf.git](https://github.com/offbeatforge/zoom-to-pdf.git)
cd zoom-to-pdf
uv python install
uv sync --frozen --no-install-project
.venv\Scripts\python.exe zoom_lecture_pipeline.py
```

> **Note:** Use `--no-install-project` and invoke scripts directly via `.venv\Scripts\python.exe` instead of `uv run`.

### Verification & Local Build

- **Run DPAPI key-storage tests:** `.venv\Scripts\python.exe test_key_security.py`
- **Build executable & installer:** install PyInstaller (`uv pip install pyinstaller`), then run `.venv\Scripts\python.exe build_exe.py` and `.venv\Scripts\python.exe build_installer.py` (requires [Inno Setup 6](https://jrsoftware.org/isinfo.php)).

For module layout, data flow, and CI/CD build invariants, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Support Development

If **Zoom to PDF** saves you time during lectures or research, you can support ongoing updates and new utilities from **Offbeat Forge**:

👉 **[Support Offbeat Forge](https://offbeatforge.github.io/support/)**

---

## License & Disclaimer

- **License:** Distributed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [`LICENSE`](LICENSE) for details.
- **Trademark Disclaimer:** *Zoom to PDF is an independent tool and is not affiliated with, endorsed by, or sponsored by Zoom Video Communications, Inc.*
