#!/usr/bin/env python3
"""
Offline Voice Journal
---------------------
Speak at normal volume. High-accuracy local transcription via faster-whisper.
Appends clean English text to daily markdown log files.
"""

import argparse
import queue
import queue
import wave
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000
CHANNELS = 1
DTYPE = "float32"

# VAD / continuous mode parameters (tuned for normal speaking volume)
SILENCE_THRESHOLD = 0.012          # RMS energy threshold – lower = more sensitive
MIN_SPEECH_DURATION = 0.6          # seconds of speech before we consider it real
MAX_SILENCE_DURATION = 1.4         # seconds of silence to end a segment
PRE_ROLL = 0.35                    # keep a little audio before speech starts

LOGS_DIR = Path("logs")


def get_log_path() -> Path:
    LOGS_DIR.mkdir(exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    return LOGS_DIR / f"{today}.md"


def append_to_log(text: str) -> None:
    path = get_log_path()
    timestamp = datetime.now().strftime("%H:%M")
    entry = f"\n## {timestamp}\n\n{text.strip()}\n"

    with open(path, "a", encoding="utf-8") as f:
        f.write(entry)

    print(f"\n[Saved → {path.name}] {timestamp}")
    print(f"  {text.strip()[:120]}{'...' if len(text.strip()) > 120 else ''}\n")


def list_devices() -> None:
    print("\nAvailable audio input devices:\n")
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            default = " (default)" if i == sd.default.device[0] else ""
            print(f"  [{i}] {d['name']}{default}")
    print()


def record_push_to_talk(device: Optional[int] = None) -> np.ndarray:
    """Simple push-to-talk: press Enter to start, Enter again to stop."""
    print("\n→ Press ENTER to start recording...")
    input()
    print("  Recording... Speak now. Press ENTER to stop.")

    frames = []

    def callback(indata, frames_count, time_info, status):
        if status:
            print(status, file=sys.stderr)
        frames.append(indata.copy())

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype=DTYPE,
        device=device,
        callback=callback,
    ):
        input()

    audio = np.concatenate(frames, axis=0).flatten()
    print(f"  Recorded {len(audio) / SAMPLE_RATE:.1f}s")
    return audio


def continuous_listen(
    model: WhisperModel,
    device: Optional[int] = None,
    language: str = "en",
) -> None:
    """
    Continuous listening with simple energy-based VAD.
    Tuned so normal speaking volume works without shouting.
    """
    print("\nContinuous mode active.")
    print("Speak at normal volume. Pause when finished with a thought.")
    print("Press Ctrl+C to quit.\n")

    buffer = []
    speech_started = False
    silence_samples = 0
    speech_samples = 0
    pre_roll_buffer = []

    max_silence_samples = int(MAX_SILENCE_DURATION * SAMPLE_RATE)
    min_speech_samples = int(MIN_SPEECH_DURATION * SAMPLE_RATE)
    pre_roll_samples = int(PRE_ROLL * SAMPLE_RATE)

    def process_segment(audio: np.ndarray):
        if len(audio) < SAMPLE_RATE * 0.4:  # ignore very short blips
            return
        print("  Transcribing...", end="", flush=True)
        segments, info = model.transcribe(
            audio,
            language=language,
            beam_size=5,
            vad_filter=True,          # faster-whisper internal VAD helps further
            vad_parameters=dict(min_silence_duration_ms=400),
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        if text:
            append_to_log(text)
        else:
            print(" (no speech detected)")

    def callback(indata, frames, time_info, status):
        nonlocal speech_started, silence_samples, speech_samples, buffer, pre_roll_buffer

        if status:
            print(status, file=sys.stderr)

        audio_chunk = indata[:, 0].copy()
        rms = np.sqrt(np.mean(audio_chunk ** 2))

        # Keep a short pre-roll so we don't cut the beginning of words
        pre_roll_buffer.append(audio_chunk)
        total_pre = sum(len(c) for c in pre_roll_buffer)
        while total_pre > pre_roll_samples and pre_roll_buffer:
            total_pre -= len(pre_roll_buffer[0])
            pre_roll_buffer.pop(0)

        if rms > SILENCE_THRESHOLD:
            if not speech_started:
                # Start of speech – include pre-roll
                buffer = pre_roll_buffer.copy()
                speech_started = True
                print("  ● Listening...", end="\r", flush=True)
            buffer.append(audio_chunk)
            speech_samples += len(audio_chunk)
            silence_samples = 0
        else:
            if speech_started:
                buffer.append(audio_chunk)
                silence_samples += len(audio_chunk)

                if silence_samples > max_silence_samples and speech_samples > min_speech_samples:
                    # End of utterance
                    full_audio = np.concatenate(buffer)
                    speech_started = False
                    silence_samples = 0
                    speech_samples = 0
                    buffer = []
                    pre_roll_buffer = []
                    print(" " * 40, end="\r")  # clear line
                    process_segment(full_audio)

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype=DTYPE,
            device=device,
            callback=callback,
            blocksize=int(SAMPLE_RATE * 0.1),  # 100 ms blocks
        ):
            while True:
                time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n\nStopped by user.")


def main():
    parser = argparse.ArgumentParser(
        description="Offline Voice Journal – speak and save daily notes as text"
    )
    parser.add_argument(
        "--model",
        default="medium",
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        help="Whisper model size (default: medium)",
    )
    parser.add_argument(
        "--mode",
        default="continuous",
        choices=["continuous", "ptt"],
        help="continuous (VAD) or ptt (push-to-talk)",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Audio input device index (use --list-devices)",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available microphones and exit",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Language code for transcription (default: en)",
    )
    parser.add_argument(
        "--compute-type",
        default="auto",
        help="faster-whisper compute type (auto, float16, int8, etc.)",
    )

    args = parser.parse_args()

    if args.list_devices:
        list_devices()
        return

    print(f"Loading Whisper model '{args.model}' (this may take a moment on first run)...")
    model = WhisperModel(
        args.model,
        device="cuda" if args.compute_type != "cpu" else "cpu",
        compute_type=args.compute_type if args.compute_type != "auto" else "default",
    )
    print("Model ready.\n")

    if args.mode == "ptt":
        while True:
            try:
                audio = record_push_to_talk(device=args.device)
                print("  Transcribing...", end="", flush=True)
                segments, _ = model.transcribe(
                    audio,
                    language=args.language,
                    beam_size=5,
                    vad_filter=True,
                )
                text = " ".join(seg.text.strip() for seg in segments).strip()
                if text:
                    append_to_log(text)
                else:
                    print(" (no speech detected)")
            except KeyboardInterrupt:
                print("\nStopped.")
                break
    else:
        continuous_listen(model, device=args.device, language=args.language)


if __name__ == "__main__":
    main()
