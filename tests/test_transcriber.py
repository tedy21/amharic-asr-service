import pytest

from app.audio import to_wav_16k_mono
from app.transcriber import FakeTranscriber, Transcriber, get_transcriber


def test_fake_transcriber_follows_interface(tone, tmp_path):
    wav = to_wav_16k_mono(tone(seconds=2.0), tmp_path / "a.wav")
    t: Transcriber = FakeTranscriber("ሰላም")
    result = t.transcribe(wav)
    assert result.text == "ሰላም"
    assert result.model == "fake"
    assert result.segments[0].start == 0.0
    assert result.segments[0].end == pytest.approx(2.0, abs=0.05)


def test_get_transcriber_fake():
    assert get_transcriber("fake").name == "fake"


def test_get_transcriber_unknown():
    with pytest.raises(ValueError, match="Unknown transcriber"):
        get_transcriber("nope")
