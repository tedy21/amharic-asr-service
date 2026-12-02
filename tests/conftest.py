import subprocess
from pathlib import Path

import pytest


def make_tone(path: Path, seconds: float, fmt: str | None = None) -> Path:
    """Generate a sine tone with ffmpeg, so tests need no audio files in the repo."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={seconds}:sample_rate=44100",
    ]
    if fmt:
        cmd += ["-f", fmt]
    subprocess.run([*cmd, str(path)], check=True)
    return path


@pytest.fixture
def tone(tmp_path):
    def _make(name: str = "tone.ogg", seconds: float = 2.0, fmt: str | None = None) -> Path:
        return make_tone(tmp_path / name, seconds, fmt)

    return _make
