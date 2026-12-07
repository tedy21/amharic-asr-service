"""Worker process setup and the MMS chunking, without loading a real model."""

import os
from types import SimpleNamespace

import pytest

from app.config import Settings, parse_env_value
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


def test_settings_refuse_to_start_without_a_database(monkeypatch):
    # No silent fallback to the development database and its weak password.
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(SystemExit, match="Set DATABASE_URL"):
        Settings.from_env().check()
    monkeypatch.setenv("DATABASE_URL", "sqlite:///x.db")
    Settings.from_env().check()


async def test_api_does_not_start_without_a_database(tmp_path):
    from app.main import create_app

    app = create_app(Settings(audio_dir=tmp_path))
    with pytest.raises(SystemExit, match="DATABASE_URL"):
        async with app.router.lifespan_context(app):
            pass


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("true", True), ("ON", True), ("1", True), ("false", False), ("no", False)],
)
def test_booleans_from_env_are_parsed_not_cast(raw, expected):
    assert parse_env_value(bool, "flag", raw) is expected


@pytest.mark.parametrize(("kind", "raw"), [(bool, "maybe"), (int, "ten"), (float, "1,5")])
def test_unclear_env_values_are_refused_with_the_variable_name(kind, raw):
    with pytest.raises(SystemExit, match="FLAG must be"):
        parse_env_value(kind, "flag", raw)


def test_mms_decodes_what_it_is_given_in_one_pass(tmp_path, tone):
    """MMSTranscriber with a stub model. Splitting is transcribe_in_chunks' job, not its own."""
    torch = pytest.importorskip("torch")
    from app.audio import to_wav_16k_mono
    from app.transcriber import MMSTranscriber

    calls = []

    class StubProcessor:
        def __call__(self, audio, sampling_rate, return_tensors):
            calls.append(len(audio) / sampling_rate)
            return {"input_values": torch.zeros(1, len(audio))}

        def decode(self, ids):
            return "ሰላም"

    class StubModel:
        def __call__(self, **inputs):
            return SimpleNamespace(logits=torch.zeros(1, 10, 5))

    mms = MMSTranscriber.__new__(MMSTranscriber)  # skip loading the 4 GB model
    mms.name, mms._torch = "mms-stub", torch
    mms._processor, mms._model = StubProcessor(), StubModel()

    wav = to_wav_16k_mono(tone("clip.ogg", seconds=12), tmp_path / "clip.wav")
    result = mms.transcribe(wav)

    assert calls == [pytest.approx(12, abs=0.1)]
    assert result.text == "ሰላም"
    assert (result.segments[0].start, result.segments[0].end) == (0.0, pytest.approx(12, abs=0.1))
