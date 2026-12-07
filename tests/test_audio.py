import subprocess
import wave

import pytest

from app.audio import (
    SAMPLE_RATE,
    AudioTooLarge,
    InvalidAudio,
    UnsupportedFormat,
    load_wav,
    probe,
    to_wav_16k_mono,
    validate,
)


@pytest.mark.parametrize("name", ["a.ogg", "a.mp3", "a.wav", "a.m4a"])
def test_probe_accepts_allowed_formats(tone, name):
    info = probe(tone(name, seconds=2.0))
    assert info.duration_s == pytest.approx(2.0, abs=0.1)
    assert info.size_bytes > 0


def test_probe_rejects_unsupported_format(tone):
    with pytest.raises(UnsupportedFormat):
        probe(tone("a.flac"))


def test_probe_rejects_empty_file(tmp_path):
    empty = tmp_path / "empty.ogg"
    empty.write_bytes(b"")
    with pytest.raises(InvalidAudio, match="empty"):
        probe(empty)


def test_probe_rejects_non_audio(tmp_path):
    junk = tmp_path / "junk.ogg"
    junk.write_bytes(b"not audio at all" * 100)
    with pytest.raises(InvalidAudio):
        probe(junk)


def test_validate_rejects_long_audio(tone):
    with pytest.raises(AudioTooLarge) as exc:
        validate(tone(seconds=3.0), max_seconds=2)
    assert exc.value.code == "file_too_large"


def test_validate_rejects_big_file(tone):
    with pytest.raises(AudioTooLarge):
        validate(tone("a.wav", seconds=1.0), max_bytes=1000)


def test_convert_gives_16k_mono_wav(tone, tmp_path):
    out = to_wav_16k_mono(tone("a.mp3", seconds=1.5), tmp_path / "out.wav")
    with wave.open(str(out)) as wf:
        assert wf.getframerate() == SAMPLE_RATE
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
    audio = load_wav(out)
    assert len(audio) == pytest.approx(1.5 * SAMPLE_RATE, rel=0.05)
    assert audio.min() >= -1.0 and audio.max() <= 1.0


def test_load_wav_rejects_wrong_rate(tone):
    with pytest.raises(InvalidAudio):
        load_wav(tone("raw.wav"))  # 44.1 kHz, not converted


def test_a_decoder_that_hangs_is_invalid_audio(tone, monkeypatch):
    # A file crafted to stall ffprobe/ffmpeg must not surface as a crash (500, or retries).
    def hang(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    path = tone("a.ogg")
    monkeypatch.setattr(subprocess, "run", hang)
    with pytest.raises(InvalidAudio, match="damaged"):
        probe(path)
    with pytest.raises(InvalidAudio, match="damaged"):
        to_wav_16k_mono(path, path.with_suffix(".wav"))
