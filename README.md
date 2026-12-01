# Offline Voice Journal

Fully offline speech-to-text daily journaling system.

Speak at a normal conversational volume. The system detects speech segments, transcribes them with high accuracy using **faster-whisper**, and appends clean English text to a dated markdown note file.

No cloud services. No API keys. Everything runs locally.

## Key Features

- **High accuracy** – Uses OpenAI Whisper models via `faster-whisper` (CTranslate2 backend)
- **Normal speaking volume** – Voice Activity Detection (VAD) + proper audio handling so you do not need to shout
- **Daily log files** – Automatically creates and appends to `logs/YYYY-MM-DD.md`
- **Timestamps** – Each entry is prefixed with the local time
- **Two modes**:
  - Continuous listening with automatic speech segmentation (recommended)
  - Push-to-talk (press Enter to start/stop)
- **Configurable model size** – `tiny`, `base`, `small`, `medium`, `large-v3` (trade-off between speed and accuracy)

## Recommended Setup for Accuracy + Sensitivity

| Goal                        | Recommended Model | Notes                                      |
|----------------------------|-------------------|--------------------------------------------|
| Best accuracy (slow)       | `large-v3`        | Highest quality, needs more RAM/GPU        |
| Excellent balance          | `medium`          | Strong accuracy, reasonable speed          |
| Fast / low-resource        | `small` or `base` | Still usable, lower accuracy on quiet speech |

For quiet / normal-volume speech, prefer **medium** or **large-v3** and ensure your microphone gain is reasonable (not muted, not extremely low).

## Requirements

- Python 3.10+
- A working microphone
- (Optional but recommended) NVIDIA GPU with CUDA for much faster transcription

## Installation

```bash
git clone https://github.com/Mohamadx2/offline-voice-journal.git
cd offline-voice-journal
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The first run will download the chosen Whisper model (one-time).

## Usage

### Continuous mode (recommended)

```bash
python voice_journal.py
```

Just start speaking. When you pause, the system finalizes the segment and appends it to today’s log. Press `Ctrl+C` to quit.

### Choose model size

```bash
python voice_journal.py --model medium
python voice_journal.py --model large-v3
```

### Push-to-talk mode

```bash
python voice_journal.py --mode ptt
```

Press Enter to start recording, speak, press Enter again to stop and transcribe.

### List available audio devices

```bash
python voice_journal.py --list-devices
```

### Select a specific microphone

```bash
python voice_journal.py --device 1
```

## Output Format

Logs are stored in the `logs/` directory:

```
logs/
  2026-12-02.md
  2026-12-03.md
  ...
```

Example entry:

```markdown
## 00:42

I finished the core structure of the offline voice journal today. The VAD is working well at normal speaking volume.

## 01:15

Need to test the large-v3 model tomorrow on longer free-form thoughts.
```

## Tips for Best Results

1. **Microphone position** – Keep the mic reasonably close (30–60 cm). Very distant mics hurt quiet speech.
2. **Environment** – Reduce heavy background noise when possible. The system has basic robustness but is not magic.
3. **Model size** – Start with `medium`. Move to `large-v3` if you need maximum accuracy and have the hardware.
4. **Language** – Currently forced to English (`language="en"`). This improves accuracy when you speak English.
5. **First run** – Model download can take a few minutes depending on your connection and chosen size.

## Privacy

All audio processing and transcription happen entirely on your machine. Nothing is sent to any server.

## License

MIT
