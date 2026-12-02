#!/usr/bin/env python3
"""Offline Voice Journal

Captures microphone audio continuously, segments speech, transcribes it locally
with faster-whisper, and appends each result as a bullet to a daily .txt file.

The audio callback deliberately does no VAD or model work. It only copies audio
into a queue so that Whisper cannot block the microphone callback and cause
PortAudio input overflows.
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16_000
CHANNELS = 1
DTYPE = "float32"
BLOCK_SIZE = int(SAMPLE_RATE * 0.1)  # 100 ms

# Energy-based speech detection. Lower the threshold if quiet speech is missed.
DEFAULT_SILENCE_THRESHOLD = 0.008
DEFAULT_MIN_SPEECH_DURATION = 0.25
DEFAULT_SILENCE_DURATION = 1.0
DEFAULT_PRE_ROLL = 0.40
DEFAULT_MAX_SEGMENT_DURATION = 25.0

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"


# ---------------------------------------------------------------------------
# Text logging
# ---------------------------------------------------------------------------
def get_log_path() -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    return LOGS_DIR / f"{datetime.now():%Y-%m-%d}.txt"


def append_to_log(text: str) -> None:
    """Append one clean bullet-point entry to today's plain-text log."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return

    timestamp = datetime.now().strftime("%H:%M:%S")
    path = get_log_path()
    with path.open("a", encoding="utf-8") as file:
        file.write(f"- [{timestamp}] {cleaned}\n")

    preview = cleaned if len(cleaned) <= 140 else cleaned[:137] + "..."
    print(f"\n[Saved to {path.relative_to(BASE_DIR)}] {timestamp}\n  {preview}\n", flush=True)


# ---------------------------------------------------------------------------
# Audio devices and transcription
# ---------------------------------------------------------------------------
def list_devices() -> None:
    print("\nAvailable audio input devices:\n")
    devices = sd.query_devices()
    default_input = sd.default.device[0]
    for index, device in enumerate(devices):
        if device["max_input_channels"] > 0:
            marker = " (default)" if index == default_input else ""
            print(f"  [{index}] {device['name']}{marker}")
    print()


def transcribe_audio(
    model: WhisperModel,
    audio: np.ndarray,
    language: str,
    beam_size: int,
) -> str:
    """Transcribe one audio segment and fully consume Faster-Whisper's generator."""
    if audio.size == 0:
        return ""

    detected_language = None if language.lower() == "auto" else language
    segments, _info = model.transcribe(
        audio,
        language=detected_language,
        beam_size=beam_size,
        vad_filter=False,  # Audio is already segmented by the local energy VAD.
        condition_on_previous_text=False,
        temperature=0.0,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def record_push_to_talk(device: Optional[int] = None) -> np.ndarray:
    """Record until Enter is pressed a second time."""
    print("\nPress ENTER to start recording...")
    input()
    print("Recording. Speak now; press ENTER to stop.")

    frames: list[np.ndarray] = []
    callback_statuses: list[str] = []

    def callback(indata, frame_count, time_info, status):
        # Keep the callback lightweight: copy audio, do not print or transcribe.
        if status:
            callback_statuses.append(str(status))
        frames.append(indata.copy())

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype=DTYPE,
        device=device,
        callback=callback,
        blocksize=BLOCK_SIZE,
        latency="high",
    ):
        input()

    if not frames:
        print("No audio was captured. Check the selected microphone.")
        return np.empty(0, dtype=np.float32)

    if callback_statuses:
        print("Audio input notices:", "; ".join(callback_statuses[-3:]), file=sys.stderr)

    audio = np.concatenate(frames, axis=0).reshape(-1).astype(np.float32, copy=False)
    print(f"Recorded {len(audio) / SAMPLE_RATE:.1f} seconds.")
    return audio


# ---------------------------------------------------------------------------
# Voice activity detection
# ---------------------------------------------------------------------------
class EnergySegmenter:
    """Turn small microphone blocks into utterances using RMS energy."""

    def __init__(
        self,
        threshold: float,
        min_speech_duration: float,
        silence_duration: float,
        pre_roll: float,
        max_segment_duration: float,
    ) -> None:
        self.threshold = threshold
        self.min_speech_samples = int(min_speech_duration * SAMPLE_RATE)
        self.max_silence_samples = int(silence_duration * SAMPLE_RATE)
        self.pre_roll_samples = max(0, int(pre_roll * SAMPLE_RATE))
        self.max_segment_samples = int(max_segment_duration * SAMPLE_RATE)

        self.pre_roll: deque[np.ndarray] = deque()
        self.pre_roll_count = 0
        self.buffer: list[np.ndarray] = []
        self.buffer_count = 0
        self.speech_started = False
        self.speech_samples = 0
        self.silence_samples = 0

    def _remember_quiet_chunk(self, chunk: np.ndarray) -> None:
        if self.pre_roll_samples <= 0:
            return

        self.pre_roll.append(chunk)
        self.pre_roll_count += len(chunk)

        # Keep exactly the most recent pre-roll window, trimming the oldest
        # block when a callback block is larger than the requested window.
        while self.pre_roll and self.pre_roll_count > self.pre_roll_samples:
            excess = self.pre_roll_count - self.pre_roll_samples
            oldest = self.pre_roll[0]
            if excess >= len(oldest):
                self.pre_roll.popleft()
                self.pre_roll_count -= len(oldest)
            else:
                self.pre_roll[0] = oldest[excess:].copy()
                self.pre_roll_count -= excess

    def _reset(self) -> None:
        self.pre_roll.clear()
        self.pre_roll_count = 0
        self.buffer.clear()
        self.buffer_count = 0
        self.speech_started = False
        self.speech_samples = 0
        self.silence_samples = 0

    def _finish_segment(self) -> Optional[np.ndarray]:
        result = None
        if self.speech_started and self.speech_samples >= self.min_speech_samples and self.buffer:
            result = np.concatenate(self.buffer).astype(np.float32, copy=False)
        self._reset()
        return result

    def feed(self, chunk: np.ndarray) -> list[np.ndarray]:
        """Consume one mono float audio block and return any completed segments."""
        if chunk.size == 0:
            return []

        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(np.square(chunk), dtype=np.float64)))
        completed: list[np.ndarray] = []

        if rms >= self.threshold:
            if not self.speech_started:
                # The current chunk is already in pre-roll; do not append it twice.
                self._remember_quiet_chunk(chunk.copy())
                self.buffer = list(self.pre_roll)
                self.buffer_count = sum(len(part) for part in self.buffer)
                self.speech_started = True
                self.speech_samples = len(chunk)
            else:
                self.buffer.append(chunk.copy())
                self.buffer_count += len(chunk)
                self.speech_samples += len(chunk)

            self.silence_samples = 0
        elif self.speech_started:
            self.buffer.append(chunk.copy())
            self.buffer_count += len(chunk)
            self.silence_samples += len(chunk)
        else:
            self._remember_quiet_chunk(chunk.copy())

        if self.speech_started and self.silence_samples >= self.max_silence_samples:
            finished = self._finish_segment()
            if finished is not None:
                completed.append(finished)
        elif self.speech_started and self.buffer_count >= self.max_segment_samples:
            # Prevent an uninterrupted microphone/noise stream from creating
            # an indefinitely growing audio buffer. No audio is discarded here.
            finished = self._finish_segment()
            if finished is not None:
                completed.append(finished)

        return completed

    def flush(self) -> list[np.ndarray]:
        """Return the final partial utterance when the user stops the program."""
        finished = self._finish_segment()
        return [finished] if finished is not None else []


# ---------------------------------------------------------------------------
# Continuous recording pipeline
# ---------------------------------------------------------------------------
def continuous_listen(
    model: WhisperModel,
    device: Optional[int],
    language: str,
    beam_size: int,
    threshold: float,
    min_speech_duration: float,
    silence_duration: float,
    pre_roll: float,
    max_segment_duration: float,
) -> None:
    """Capture audio, segment it on one thread, and transcribe on another."""
    audio_queue: queue.Queue = queue.Queue(maxsize=500)
    segment_queue: queue.Queue = queue.Queue(maxsize=100)
    status_queue: queue.Queue = queue.Queue(maxsize=20)
    stats = {"dropped_audio_blocks": 0}

    segmenter = EnergySegmenter(
        threshold=threshold,
        min_speech_duration=min_speech_duration,
        silence_duration=silence_duration,
        pre_roll=pre_roll,
        max_segment_duration=max_segment_duration,
    )

    def audio_callback(indata, frame_count, time_info, status):
        # Never run Whisper, VAD, print(), or disk I/O in this callback.
        if status:
            try:
                status_queue.put_nowait(str(status))
            except queue.Full:
                pass
        try:
            audio_queue.put_nowait(indata[:, 0].copy())
        except queue.Full:
            stats["dropped_audio_blocks"] += 1

    def transcription_worker() -> None:
        while True:
            audio = segment_queue.get()
            try:
                if audio is None:
                    return
                print("Transcribing speech segment...", flush=True)
                try:
                    text = transcribe_audio(model, audio, language, beam_size)
                    if text:
                        append_to_log(text)
                    else:
                        print("No words recognised in that segment.", flush=True)
                except Exception as exc:
                    print(f"Transcription error: {exc}", file=sys.stderr, flush=True)
            finally:
                segment_queue.task_done()

    worker = threading.Thread(target=transcription_worker, name="whisper-transcriber", daemon=False)
    worker.start()

    def submit_segments(segments: list[np.ndarray]) -> None:
        for audio in segments:
            # A large queue allows recording to continue while CPU inference
            # works through earlier segments. Backpressure applies only if the
            # model cannot keep up for an extended period.
            segment_queue.put(audio)

    print("\nContinuous recording is active.")
    print("Speak normally and pause briefly between thoughts.")
    print("Entries are saved as bullet points in logs/YYYY-MM-DD.txt")
    print("Press Ctrl+C to stop and save the last partial segment.\n")

    last_warning_time = 0.0
    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype=DTYPE,
            device=device,
            callback=audio_callback,
            blocksize=BLOCK_SIZE,
            latency="high",
        ):
            while True:
                try:
                    chunk = audio_queue.get(timeout=0.2)
                    submit_segments(segmenter.feed(chunk))
                except queue.Empty:
                    pass

                while True:
                    try:
                        notice = status_queue.get_nowait()
                        print(f"Audio input notice: {notice}", file=sys.stderr, flush=True)
                    except queue.Empty:
                        break

                dropped = stats["dropped_audio_blocks"]
                now = time.monotonic()
                if dropped and now - last_warning_time >= 5.0:
                    print(
                        f"WARNING: {dropped} audio block(s) could not be queued. "
                        "The computer may be overloaded or the audio queue too small.",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_warning_time = now
    except KeyboardInterrupt:
        print("\nStopping microphone...", flush=True)
    finally:
        # The stream has closed, so no more callback blocks will be added.
        # Process blocks already waiting before flushing the last utterance.
        while True:
            try:
                chunk = audio_queue.get_nowait()
            except queue.Empty:
                break
            submit_segments(segmenter.feed(chunk))

        submit_segments(segmenter.flush())
        segment_queue.put(None)  # FIFO: all queued segments are transcribed first.
        worker.join()

    if stats["dropped_audio_blocks"]:
        print(
            f"Finished with {stats['dropped_audio_blocks']} dropped audio block(s).",
            file=sys.stderr,
        )
    print("Voice journal stopped.\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline Voice Journal – transcribe speech into daily bullet-point text files"
    )
    parser.add_argument(
        "--model",
        default="small",
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        help="Whisper model size (default: small; tiny/base are faster on weaker CPUs)",
    )
    parser.add_argument(
        "--mode",
        default="continuous",
        choices=["continuous", "ptt"],
        help="continuous microphone mode or push-to-talk mode",
    )
    parser.add_argument("--device", type=int, default=None, help="Microphone index; use --list-devices")
    parser.add_argument("--list-devices", action="store_true", help="List microphones and exit")
    parser.add_argument(
        "--language",
        default="en",
        help="Language code such as en or de; use auto for automatic detection (default: en)",
    )
    parser.add_argument(
        "--whisper-device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Inference device (default: cpu, avoids the earlier CUDA driver error)",
    )
    parser.add_argument(
        "--compute-type",
        default=None,
        help="CTranslate2 compute type; defaults to int8 on CPU and float16 on CUDA",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=min(8, max(1, (os.cpu_count() or 4) - 1)),
        help="CPU threads used by CTranslate2 (default: up to 8, leaving one core free)",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=1,
        help="Whisper beam size; 1 is faster, 3 or 5 may improve accuracy but use more CPU",
    )
    parser.add_argument("--silence-threshold", type=float, default=DEFAULT_SILENCE_THRESHOLD)
    parser.add_argument("--min-speech-duration", type=float, default=DEFAULT_MIN_SPEECH_DURATION)
    parser.add_argument("--silence-duration", type=float, default=DEFAULT_SILENCE_DURATION)
    parser.add_argument("--pre-roll", type=float, default=DEFAULT_PRE_ROLL)
    parser.add_argument("--max-segment-duration", type=float, default=DEFAULT_MAX_SEGMENT_DURATION)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list_devices:
        list_devices()
        return

    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be at least 1")
    if args.beam_size < 1:
        parser.error("--beam-size must be at least 1")
    if args.silence_threshold < 0:
        parser.error("--silence-threshold cannot be negative")

    compute_type = args.compute_type or ("int8" if args.whisper_device == "cpu" else "float16")
    print(
        f"Loading Whisper '{args.model}' on {args.whisper_device} "
        f"(compute_type={compute_type}, cpu_threads={args.cpu_threads})...",
        flush=True,
    )

    model = WhisperModel(
        args.model,
        device=args.whisper_device,
        compute_type=compute_type,
        cpu_threads=args.cpu_threads,
        num_workers=1,
    )
    print("Whisper model ready.\n", flush=True)

    if args.mode == "ptt":
        while True:
            try:
                audio = record_push_to_talk(device=args.device)
                if audio.size == 0:
                    continue
                print("Transcribing...", flush=True)
                text = transcribe_audio(model, audio, args.language, args.beam_size)
                if text:
                    append_to_log(text)
                else:
                    print("No speech recognised.")
            except KeyboardInterrupt:
                print("\nStopped.")
                break
    else:
        continuous_listen(
            model=model,
            device=args.device,
            language=args.language,
            beam_size=args.beam_size,
            threshold=args.silence_threshold,
            min_speech_duration=args.min_speech_duration,
            silence_duration=args.silence_duration,
            pre_roll=args.pre_roll,
            max_segment_duration=args.max_segment_duration,
        )


if __name__ == "__main__":
    main()
