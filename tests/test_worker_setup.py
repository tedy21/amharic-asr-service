"""Worker process setup and the MMS chunking, without loading a real model."""

import os
from types import SimpleNamespace

import pytest

from app.config import Settings
from worker.main import apply_cpu_limits


def test_cpu_limits_are_applied(monkeypatch):
    niced = []
    monkeypatch.setattr(os, "nice", niced.append)  # never lower the test process itself
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)

    apply_cpu_limits(Settings(worker_threads=3, worker_nice=10))
    assert os.environ["OMP_NUM_THREADS"] == os.environ["MKL_NUM_THREADS"] == "3"
    assert niced == [10]


def test_cpu_limits_can_be_disabled(monkeypatch):
    niced = []
    monkeypatch.setattr(os, "nice", niced.append)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)

    apply_cpu_limits(Settings(worker_threads=0, worker_nice=0))
    assert "OMP_NUM_THREADS" not in os.environ
    assert niced == []


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("WORKER_THREADS", "2")
    monkeypatch.setenv("RETENTION_HOURS", "1.5")
    monkeypatch.setenv("AUDIO_DIR", "/tmp/x")
    s = Settings.from_env()
    assert (s.worker_threads, s.retention_hours, str(s.audio_dir)) == (2, 1.5, "/tmp/x")


def test_mms_transcribes_in_quiet_point_chunks(tmp_path, tone):
    """MMSTranscriber with a stub model: each chunk is decoded once, with the right times."""
    torch = pytest.importorskip("torch")
    from app.audio import to_wav_16k_mono
    from app.transcriber import MMSTranscriber

    calls = []

    class StubProcessor:
        def __call__(self, audio, sampling_rate, return_tensors):
            calls.append(len(audio) / sampling_rate)
            return {"input_values": torch.zeros(1, len(audio))}

        def decode(self, ids):
            return f"chunk{len(calls)}"

    class StubModel:
        def __call__(self, **inputs):
            return SimpleNamespace(logits=torch.zeros(1, 10, 5))

    mms = MMSTranscriber.__new__(MMSTranscriber)  # skip loading the 4 GB model
    mms.name, mms._torch = "mms-stub", torch
    mms._processor, mms._model = StubProcessor(), StubModel()

    wav = to_wav_16k_mono(tone("long.ogg", seconds=50), tmp_path / "long.wav")
    result = mms.transcribe(wav)

    assert len(calls) >= 2 and all(c <= MMSTranscriber.CHUNK_SECONDS * 1.25 for c in calls)
    assert sum(calls) == pytest.approx(50, abs=0.1)
    assert result.text == " ".join(f"chunk{i + 1}" for i in range(len(calls)))
    assert result.segments[0].start == 0.0
    assert result.segments[-1].end == pytest.approx(50, abs=0.1)
    assert all(a.end == b.start for a, b in zip(result.segments, result.segments[1:], strict=False))
