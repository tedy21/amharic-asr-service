import numpy as np

from app.chunking import plan_chunks

SR = 16_000


def noise(seconds: float, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-0.5, 0.5, int(seconds * SR)).astype(np.float32)


def test_empty_and_short_audio():
    assert plan_chunks(np.zeros(0, dtype=np.float32)) == []
    assert plan_chunks(noise(24)) == [(0, 24 * SR)]  # up to target + slack stays whole


def test_cuts_land_in_silence():
    audio = noise(60)
    for gap_start in (18.0, 41.0):  # 0.3 s of silence
        audio[int(gap_start * SR) : int((gap_start + 0.3) * SR)] = 0
    chunks = plan_chunks(audio, target_s=20, slack_s=5)
    cuts = [end / SR for _, end in chunks[:-1]]
    assert len(cuts) == 2
    assert 18.0 <= cuts[0] <= 18.3
    assert 41.0 <= cuts[1] <= 41.3


def test_chunks_cover_everything_within_bounds():
    audio = noise(300)  # the 5-minute maximum
    chunks = plan_chunks(audio, target_s=20, slack_s=5)
    assert chunks[0][0] == 0 and chunks[-1][1] == len(audio)
    assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:], strict=False))
    assert all((end - start) / SR <= 25 for start, end in chunks)
    assert all((end - start) / SR >= 15 for start, end in chunks[:-1])
