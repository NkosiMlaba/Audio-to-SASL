# SASL Avatar -- Audio to South African Sign Language

A Flask web app that translates spoken English audio into animated South African Sign Language (SASL) using a 6-stage pipeline: Whisper ASR, spaCy NLP, SASL grammar reordering, FAISS semantic sign lookup, and a Mixamo 3D avatar rendered with Three.js.

## Prerequisites

- Python 3.10+
- ffmpeg (required by Whisper for audio processing)
- A Mixamo FBX character file (see step 4)

## Installation

### 1. Clone and enter the project

```bash
cd Audio-SASL
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

Then download the spaCy English model:

```bash
python -m spacy download en_core_web_sm
```

### 4. Install ffmpeg

Whisper requires the `ffmpeg` binary on your system PATH.

```bash
# Windows (winget)
winget install --id Gyan.FFmpeg

# Windows (chocolatey, requires admin)
choco install ffmpeg -y

# Ubuntu / Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg
```

Verify it works:

```bash
ffmpeg -version
```

### 5. Add the Mixamo avatar

1. Go to [mixamo.com](https://www.mixamo.com/) and sign in with a free Adobe account.
2. Pick a character from the **Characters** tab.
3. Go to **Animations**, search for "Breathing Idle", and select it.
4. Click **Download** with these settings:
   - Format: **FBX Binary (.fbx)**
   - Skin: **With Skin**
   - Frames per Second: **30**
   - Keyframe Reduction: **none**
5. Place the downloaded file at `Avatars/Breathing Idle.fbx`.

The app also works without the FBX file (falls back to a skeleton-based avatar).

## Running

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

First run downloads the Whisper `small` model (~461 MB) and the sentence-transformer model (~80 MB). These are cached in `~/.cache/` and only downloaded once.

## Usage

The web UI has three input modes:

- **Type** -- enter any English sentence (e.g. "I want water please")
- **Audio file** -- upload a .wav, .mp3, or .m4a file
- **Microphone** -- record directly (requires PortAudio / sounddevice)

The left panel shows the pipeline stages in real time. The right panel renders the Mixamo character signing the translated SASL sequence.

## Project Structure

```
Audio-SASL/
  app.py                 Flask backend (pipeline + API routes)
  requirements.txt       Python dependencies
  templates/
    index.html           Web UI (Three.js avatar + pipeline dashboard)
  Avatars/
    Breathing Idle.fbx   Mixamo character with idle animation
  uploads/               Temporary audio file uploads
  sasl_kb.json           Sign knowledge base (auto-generated on first run)
```

## How It Works

```
Audio / Text input
  -> Stage 1-2: Whisper ASR (speech to text)
  -> Stage 3:   spaCy NLP (tokenisation, POS tagging)
  -> Stage 4:   SASL Grammar Reordering (English SVO -> Topic-Comment)
  -> Stage 5:   FAISS Knowledge Base Lookup (semantic similarity + fingerspell fallback)
  -> Stage 6:   Three.js Avatar Rendering (Mixamo FBX + hand bone rotation)
```

SASL uses Topic-Comment structure: "I want water" becomes `WATER ME WANT`. The grammar reordering module applies rules from Penn and Reagan (1994) to transform English word order to SASL order.

When a word is not in the 30-sign knowledge base, the system uses cosine similarity (all-MiniLM-L6-v2 embeddings) to find the closest sign. If no sign scores above the 0.45 threshold, the word is fingerspelled letter by letter.
