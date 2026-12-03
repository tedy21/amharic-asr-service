"""Split long audio into chunks at quiet points (requirements, section 11: chunk by chunk).

Each chunk is transcribed separately, so memory stays flat for 5-minute files and the
text can be shown as it arrives. Cutting in the quietest 50 ms near each boundary keeps
words whole without a voice-activity model; Silero VAD is the upgrade if cuts hurt accuracy.
"""

from __future__ import annotations

import numpy as np

from app.audio import SAMPLE_RATE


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
