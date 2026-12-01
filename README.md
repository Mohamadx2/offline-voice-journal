# Offline Voice Journal

A fully offline speech-to-text system for daily personal journaling.

The user speaks at ordinary conversational volume. The system detects speech segments through voice activity detection, transcribes them locally with high accuracy using faster-whisper, and appends the resulting English text to a dated markdown note file. No network requests are made after the initial model download.

## Design Goals

- **Offline operation** — All audio processing and transcription occur on the local machine.
- **Usable sensitivity** — Engineered so that normal speaking volume is sufficient; shouting is unnecessary.
- **Practical accuracy** — Leverages Whisper models (via the faster-whisper CTranslate2 backend) with configurable size to balance fidelity and computational cost.
- **Minimal friction** — Continuous listening mode with automatic segmentation, or explicit push-to-talk.
- **Simple persistence** — Entries are written to plain markdown files organised by date.

## Features

- High-accuracy local transcription powered by OpenAI Whisper models through `faster-whisper`
- Energy-based Voice Activity Detection tuned for conversational volume, with pre-roll buffering
- Automatic daily log files (`logs/YYYY-MM-DD.md`) with local timestamps
- Two interaction modes:
  - Continuous (VAD-driven segmentation) — recommended for free-form journaling
  - Push-to-talk — explicit start/stop via keyboard
- Selectable model sizes: `tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3`
- Forced English language setting for improved accuracy on English speech
- Optional device selection and device listing

## Model Selection Guidance

| Priority                        | Recommended Model | Remarks                                              |
|--------------------------------|-------------------|------------------------------------------------------|
| Maximum accuracy               | `large-v3`        | Highest quality; requires more memory and is slower  |
| Best overall balance           | `medium`          | Strong accuracy with acceptable latency (default)    |
| Speed / low-resource systems   | `small` or `base` | Usable, but more errors on quiet or accented speech  |

For reliable performance at normal speaking volume, prefer `medium` or larger and ensure the microphone input level is not set excessively low in the operating system.

## Requirements

- Python 3.10 or newer
- A functional microphone
- (Strongly recommended) NVIDIA GPU with CUDA support for substantially faster inference

## Installation

```bash
git clone https://github.com/Mohamadx2/offline-voice-journal.git
cd offline-voice-journal
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The first execution downloads the selected Whisper model (one-time cost).

## Usage

### Continuous mode (recommended)

```bash
python voice_journal.py
```

Speak at a normal volume. When a natural pause occurs, the system finalises the segment and appends it to the current day’s log. Terminate with `Ctrl+C`.

### Explicit model selection

```bash
python voice_journal.py --model medium
python voice_journal.py --model large-v3
```

### Push-to-talk mode

```bash
python voice_journal.py --mode ptt
```

Press Enter to begin recording, speak, then press Enter again to stop and transcribe.

### Audio device inspection

```bash
python voice_journal.py --list-devices
```

### Specific microphone selection

```bash
python voice_journal.py --device 1
```

## Output Format

Transcripts are stored under the `logs/` directory:

```
logs/
├── 2026-12-02.md
├── 2026-12-03.md
└── ...
```

Example content:

```markdown
## 00:42

I finished the core structure of the offline voice journal today. The voice activity detection responds well at ordinary speaking volume.

## 01:15

Tomorrow I intend to evaluate the large-v3 model on longer free-form reflections.
```

## Practical Recommendations

1. **Microphone distance** — Maintain approximately 30–60 cm between the mouth and the microphone. Excessive distance reduces signal quality for quiet speech.
2. **Acoustic environment** — Moderate background noise is tolerated, but heavy interference degrades results.
3. **Model choice** — Begin with `medium`. Escalate to `large-v3` only when higher fidelity is required and hardware resources permit.
4. **Language setting** — The system currently forces English (`language="en"`), which improves accuracy when the spoken language is English.
5. **Initial run** — Model download duration depends on network speed and the chosen model size.

## Privacy Considerations

Audio never leaves the local machine. Transcription is performed entirely offline after the model has been cached.

## License

MIT
