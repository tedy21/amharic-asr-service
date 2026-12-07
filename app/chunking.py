"""Split long audio into chunks at quiet points (requirements, section 11: chunk by chunk).

Each chunk is transcribed separately, so memory stays flat for 5-minute files and the
text can be shown as it arrives. Cutting in the quietest 50 ms near each boundary keeps
words whole without a voice-activity model; Silero VAD is the upgrade if cuts hurt accuracy.

``transcribe_in_chunks`` is the only place audio is split for a model: the worker, the CLI
and the evaluation all call it, so CHUNK_SECONDS means the same thing everywhere.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from app.audio import SAMPLE_RATE, load_wav, write_wav
from app.transcriber import Segment, Transcriber, TranscriptResult

# Measured on MMS: 20 s gave the best CER (9.0%); see docs/decisions.md.
DEFAULT_CHUNK_SECONDS = 20.0


def transcribe_in_chunks(
    transcriber: Transcriber,
    wav_path: Path,
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
    on_chunk: Callable[[list[Segment]], None] | None = None,
) -> TranscriptResult:
    """Transcribe a 16 kHz mono WAV chunk by chunk, with times relative to the whole file.

    ``on_chunk`` gets the segments so far after every chunk (the worker saves them as
    partial text). It may raise to stop early.
    """
    samples = load_wav(wav_path)
    segments: list[Segment] = []
    with tempfile.TemporaryDirectory(prefix="asr-chunk-") as tmp:
        chunk_wav = Path(tmp) / "chunk.wav"
        for start, end in plan_chunks(samples, target_s=chunk_seconds):
            result = transcriber.transcribe(write_wav(chunk_wav, samples[start:end]))
            offset = start / SAMPLE_RATE
            segments += [
                Segment(round(seg.start + offset, 2), round(seg.end + offset, 2), seg.text)
                for seg in result.segments
                if seg.text.strip()
            ]
            if on_chunk is not None:
                on_chunk(list(segments))
    return TranscriptResult(
        text=" ".join(seg.text for seg in segments), segments=segments, model=transcriber.name
    )


def plan_chunks(
    samples: np.ndarray,
    target_s: float = 20.0,
    slack_s: float = 5.0,
    sample_rate: int = SAMPLE_RATE,
    frame_s: float = 0.05,
) -> list[tuple[int, int]]:
    """Return (start, end) sample ranges covering the audio, each about target_s long.

    Every cut lands in the quietest frame within target_s +/- slack_s of the chunk start,
    so chunks are between target_s - slack_s and target_s + slack_s long (the last one may
    be shorter).
    """
    n = len(samples)
    if n == 0:
        return []
    target, slack = int(target_s * sample_rate), int(slack_s * sample_rate)
    frame = max(1, int(frame_s * sample_rate))

    chunks, start = [], 0
    while n - start > target + slack:
        lo, hi = start + target - slack, start + target + slack
        cut = lo + _quietest_point(samples[lo:hi], frame)
        chunks.append((start, cut))
        start = cut
    chunks.append((start, n))
    return chunks


def _quietest_point(window: np.ndarray, frame: int) -> int:
    frames = len(window) // frame
    energy = (window[: frames * frame].astype(np.float64).reshape(frames, frame) ** 2).mean(axis=1)
    return int(np.argmin(energy)) * frame + frame // 2
