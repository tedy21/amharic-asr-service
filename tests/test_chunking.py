import numpy as np
import pytest

from app.audio import SAMPLE_RATE, load_wav, to_wav_16k_mono
from app.chunking import plan_chunks, transcribe_in_chunks
from app.transcriber import FakeTranscriber, Segment, TranscriptResult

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


# --- transcribe_in_chunks: the one place audio is split for a model --------------------


class CountingTranscriber(FakeTranscriber):
    """Records how long each piece it was given is."""

    def __init__(self) -> None:
        super().__init__()
        self.seconds: list[float] = []

    def transcribe(self, wav_path):
        self.seconds.append(len(load_wav(wav_path)) / SAMPLE_RATE)
        result = super().transcribe(wav_path)
        return TranscriptResult(
            text=f"c{len(self.seconds)}",
            segments=[Segment(0.0, result.segments[0].end, f"c{len(self.seconds)}")],
            model=self.name,
        )


def long_wav(tmp_path, tone, seconds: float):
    return to_wav_16k_mono(tone("long.ogg", seconds=seconds), tmp_path / "long.wav")


def test_long_audio_goes_to_the_model_in_chunks_with_whole_file_times(tmp_path, tone):
    model = CountingTranscriber()

    result = transcribe_in_chunks(model, long_wav(tmp_path, tone, 50), chunk_seconds=20)

    assert len(model.seconds) >= 2
    assert all(s <= 25 for s in model.seconds)  # target 20 s, +/- 5 s slack
    assert result.text == " ".join(f"c{i + 1}" for i in range(len(model.seconds)))
    assert result.segments[0].start == 0.0
    assert result.segments[-1].end == pytest.approx(50, abs=0.1)
    pairs = zip(result.segments, result.segments[1:], strict=False)
    assert all(a.end == pytest.approx(b.start, abs=0.01) for a, b in pairs)
    assert result.model == "fake"


def test_chunk_size_setting_is_honoured(tmp_path, tone):
    # 40 s chunks: the 50 s file splits once, near 40 s (not into ~20 s pieces).
    model = CountingTranscriber()
    transcribe_in_chunks(model, long_wav(tmp_path, tone, 50), chunk_seconds=40)
    assert len(model.seconds) == 2
    assert model.seconds[0] >= 35


def test_progress_is_reported_after_every_chunk(tmp_path, tone):
    seen: list[list[str]] = []
    transcribe_in_chunks(
        CountingTranscriber(),
        long_wav(tmp_path, tone, 50),
        chunk_seconds=20,
        on_chunk=lambda segments: seen.append([seg.text for seg in segments]),
    )
    assert seen[0] == ["c1"]
    assert seen[1] == ["c1", "c2"]
    assert len(seen) >= 2


def test_progress_callback_can_stop_the_work(tmp_path, tone):
    class Stop(Exception):
        pass

    def stop(segments):
        raise Stop

    model = CountingTranscriber()
    with pytest.raises(Stop):
        transcribe_in_chunks(model, long_wav(tmp_path, tone, 50), on_chunk=stop)
    assert len(model.seconds) == 1


def test_blank_segments_are_dropped(tmp_path, tone):
    silent = FakeTranscriber(text="  ")
    result = transcribe_in_chunks(silent, long_wav(tmp_path, tone, 5))
    assert (result.text, result.segments) == ("", [])
