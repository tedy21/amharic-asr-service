"""Audio validation and conversion with ffprobe and ffmpeg (FR-1, FR-2, FR-8)."""

from __future__ import annotations

import json
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
MAX_BYTES = 25 * 1024 * 1024
MAX_SECONDS = 5 * 60

# ffprobe reports container names; M4A shows up as "mov,mp4,m4a,...".
ALLOWED_CONTAINERS = {"ogg", "mp3", "wav", "m4a"}


class AudioError(Exception):
    """Base error. `code` matches the API error codes in the requirements, section 8."""

    code = "invalid_audio"


class InvalidAudio(AudioError):
    code = "invalid_audio"


class UnsupportedFormat(AudioError):
    code = "unsupported_format"


class AudioTooLarge(AudioError):
    code = "file_too_large"


@dataclass(frozen=True)
class AudioInfo:
    container: str
    duration_s: float
    size_bytes: int


def _run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    # A list of args (never a shell string) means a file name can't inject commands.
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        # A file crafted to stall the decoder is bad audio: the API answers 400, not 500,
        # and the worker fails the job at once instead of retrying it.
        raise InvalidAudio(f"Decoding took over {timeout:.0f} s; the file looks damaged") from exc


def probe(path: str | Path) -> AudioInfo:
    """Read container, duration and size without decoding the whole file."""
    path = Path(path).resolve()  # absolute, so a name like "-x.ogg" is never read as an option
    if not path.is_file():
        raise InvalidAudio(f"File not found: {path.name}")
    size = path.stat().st_size
    if size == 0:
        raise InvalidAudio("File is empty")

    proc = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        timeout=30,
    )
    if proc.returncode != 0:
        raise InvalidAudio("File cannot be decoded as audio")

    meta = json.loads(proc.stdout or "{}")
    streams = meta.get("streams", [])
    if not any(s.get("codec_type") == "audio" for s in streams):
        raise InvalidAudio("File has no audio stream")

    fmt = meta.get("format", {})
    names = set(fmt.get("format_name", "").split(","))
    container = next((n for n in ALLOWED_CONTAINERS if n in names), None)
    if container is None:
        raise UnsupportedFormat(f"Format {fmt.get('format_name')!r} is not allowed")

    try:
        duration = float(fmt["duration"])
    except (KeyError, ValueError) as exc:
        raise InvalidAudio("Could not read audio duration") from exc

    return AudioInfo(container=container, duration_s=duration, size_bytes=size)


def validate(
    path: str | Path, max_bytes: int = MAX_BYTES, max_seconds: float = MAX_SECONDS
) -> AudioInfo:
    """Probe and enforce size and duration limits."""
    path = Path(path)
    if path.is_file() and path.stat().st_size > max_bytes:
        raise AudioTooLarge(f"File is over {max_bytes // (1024 * 1024)} MB")
    info = probe(path)
    if info.duration_s > max_seconds:
        raise AudioTooLarge(f"Audio is {info.duration_s:.0f} s; the limit is {max_seconds:.0f} s")
    return info


def to_wav_16k_mono(src: str | Path, dst: str | Path) -> Path:
    """Convert any supported input to 16 kHz mono 16-bit WAV, the format every model expects."""
    src, dst = Path(src).resolve(), Path(dst).resolve()
    proc = _run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-sample_fmt",
            "s16",
            "-f",
            "wav",
            str(dst),
        ],
        timeout=120,
    )
    if proc.returncode != 0:
        raise InvalidAudio("ffmpeg could not convert the file")
    return dst


def write_wav(path: str | Path, samples: np.ndarray) -> Path:
    """Write float samples in [-1, 1] as a 16 kHz mono 16-bit WAV (the inverse of load_wav)."""
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())
    return Path(path)


def load_wav(path: str | Path) -> np.ndarray:
    """Load a 16 kHz mono 16-bit WAV (as written by to_wav_16k_mono) as float32 in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        if wf.getframerate() != SAMPLE_RATE or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise InvalidAudio("Expected 16 kHz mono 16-bit WAV; run to_wav_16k_mono first")
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
