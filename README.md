# Zoom to PDF

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Platform: Windows](https://img.shields.io/badge/Platform-Windows-0078D6.svg)](#quick-start)
[![Studio: Offbeat Forge](https://img.shields.io/badge/By-Offbeat_Forge-ff6b2b.svg)](https://github.com/offbeatforge)

**Zoom to PDF** (`Zoom2PDF.exe`) is a free Windows desktop utility that turns Zoom cloud recordings and local lecture videos into structured, searchable A4 PDF study notes with extracted slides and timestamped transcripts.

Built by **Offbeat Forge (Evgeny Traper)**.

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

## Quick Start

1. Download the latest **`Zoom2PDF.exe`** from [**Releases**](https://github.com/offbeatforge/zoom-to-pdf/releases).
2. Make sure [**FFmpeg**](https://ffmpeg.org/download.html) (`ffmpeg` and `ffprobe`) is installed and available in your Windows `PATH`.
3. Run `Zoom2PDF.exe`, choose **Zoom link** or **Local video**, pick a processing mode, and click **Generate PDF**.

### Optional System Enhancements

- **GPU Acceleration:** An NVIDIA GPU with CUDA libraries significantly speeds up `faster-whisper` transcription and video frame decoding.
- **Native `.pptx` Rendering:** If Microsoft PowerPoint or LibreOffice is installed on your machine, `.pptx` slides are rendered natively at full fidelity (otherwise, a built-in pure-Python XML renderer is used automatically).

---

## Running from Source

```bash
git clone https://github.com/offbeatforge/zoom-to-pdf.git
cd zoom-to-pdf
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python zoom_lecture_pipeline.py
```

---

## Support Development

If **Zoom to PDF** saves you time during lectures or research, you can support ongoing updates and new utilities from **Offbeat Forge**:

👉 **[Support Offbeat Forge](https://offbeatforge.github.io/support/)**

---

## License & Disclaimer

- **License:** Distributed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [`LICENSE`](LICENSE) for details.
- **Trademark Disclaimer:** *Zoom to PDF is an independent tool and is not affiliated with, endorsed by, or sponsored by Zoom Video Communications, Inc.*
