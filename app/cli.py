"""Phase 1 command line: transcribe one file.

uv run --extra whisper python -m app.cli note.ogg --model whisper:small
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from app.audio import AudioError, to_wav_16k_mono, validate
from app.chunking import transcribe_in_chunks
from app.transcriber import get_transcriber


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Transcribe an Amharic audio file")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", default="whisper:small", help="fake | whisper[:model] | mms")
    args = parser.parse_args(argv)

    try:
        info = validate(args.audio)
    except AudioError as exc:
        print(json.dumps({"error": {"code": exc.code, "message": str(exc)}}), file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    transcriber = get_transcriber(args.model)
    load_s = time.perf_counter() - t0

    with tempfile.TemporaryDirectory() as tmp:
        wav = to_wav_16k_mono(args.audio, Path(tmp) / "audio.wav")
        t1 = time.perf_counter()
        result = transcribe_in_chunks(transcriber, wav)
        run_s = time.perf_counter() - t1

    out = asdict(result) | {
        "audio_seconds": round(info.duration_s, 2),
        "model_load_seconds": round(load_s, 2),
        "transcribe_seconds": round(run_s, 2),
        "real_time_factor": round(run_s / info.duration_s, 3) if info.duration_s else None,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
