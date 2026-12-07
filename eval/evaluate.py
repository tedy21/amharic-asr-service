"""Compare transcribers on a clip set: WER, CER (raw and normalized), RTF, peak memory.

    uv run --extra whisper --extra mms python eval/evaluate.py \\
        --manifest data/smoke/manifest.tsv --models whisper:small mms

Manifest: a TSV with a header row and columns `path` and `reference`
(paths relative to the manifest). Each model runs in its own process so its
peak memory is measured on its own.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import resource
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import jiwer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.audio import probe, to_wav_16k_mono  # noqa: E402
from app.chunking import transcribe_in_chunks  # noqa: E402
from app.normalize import clean_whitespace, normalize  # noqa: E402
from app.transcriber import get_transcriber  # noqa: E402


@dataclass
class Clip:
    path: Path
    reference: str


@dataclass
class ModelRun:
    model: str
    hypotheses: list[str]
    audio_seconds: float
    transcribe_seconds: float
    load_seconds: float
    peak_mb: float
    anon_mb: float  # memory the process really owns (excludes mapped model files)


def read_manifest(path: Path) -> list[Clip]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    return [Clip(path.parent / r["path"], r["reference"]) for r in rows if r["reference"].strip()]


def score(references: list[str], hypotheses: list[str]) -> dict[str, float]:
    """WER/CER on raw text (whitespace only) and on normalized text."""
    raw_r = [clean_whitespace(t) for t in references]
    raw_h = [clean_whitespace(t) for t in hypotheses]
    norm_r = [normalize(t) for t in references]
    norm_h = [normalize(t) for t in hypotheses]
    return {
        "wer_raw": jiwer.wer(raw_r, raw_h),
        "cer_raw": jiwer.cer(raw_r, raw_h),
        "wer_norm": jiwer.wer(norm_r, norm_h),
        "cer_norm": jiwer.cer(norm_r, norm_h),
    }


def run_model(spec: str, wavs: list[str], durations: list[float]) -> ModelRun:
    """Runs inside a fresh child process."""
    t0 = time.perf_counter()
    transcriber = get_transcriber(spec)
    load_s = time.perf_counter() - t0

    hyps: list[str] = []
    t1 = time.perf_counter()
    for i, wav in enumerate(wavs, 1):
        hyps.append(transcribe_in_chunks(transcriber, Path(wav)).text)
        print(f"  [{spec}] {i}/{len(wavs)}", file=sys.stderr, flush=True)
    run_s = time.perf_counter() - t1

    # Peak includes memory-mapped model files, which the kernel can drop under pressure.
    # RssAnon after the run is what the worker really needs to keep resident.
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KB on Linux
    return ModelRun(spec, hyps, sum(durations), run_s, load_s, peak_kb / 1024, _anon_mb())


def _anon_mb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / 1024
    return float("nan")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--limit", type=int, default=0, help="use only the first N clips")
    args = parser.parse_args(argv)

    clips = read_manifest(args.manifest)
    if args.limit:
        clips = clips[: args.limit]
    if not clips:
        print("No clips with a reference in the manifest", file=sys.stderr)
        return 1
    refs = [c.reference for c in clips]
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    with tempfile.TemporaryDirectory() as tmp:
        wavs, durations = [], []
        for i, clip in enumerate(clips):
            durations.append(probe(clip.path).duration_s)
            wavs.append(str(to_wav_16k_mono(clip.path, Path(tmp) / f"{i:04d}.wav")))

        rows = []
        for spec in args.models:
            print(f"Running {spec} on {len(clips)} clips", file=sys.stderr)
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
                run = pool.submit(run_model, spec, wavs, durations).result()
            rows.append((run, score(refs, run.hypotheses)))

            per_clip = args.out / f"{stamp}-{spec.replace(':', '_').replace('/', '_')}.csv"
            with per_clip.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["path", "reference", "hypothesis"])
                for clip, hyp in zip(clips, run.hypotheses, strict=True):
                    w.writerow([clip.path.name, clip.reference, hyp])

    header = (
        f"Clips: {len(clips)} from {args.manifest} · {sum(durations):.0f} s of audio · {stamp}\n\n"
        "| Model | WER raw | CER raw | WER norm | CER norm | RTF | Load s | Peak MB | Anon MB |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
    )
    lines = [
        f"| {r.model} | {s['wer_raw']:.1%} | {s['cer_raw']:.1%} | {s['wer_norm']:.1%} "
        f"| {s['cer_norm']:.1%} | {r.transcribe_seconds / r.audio_seconds:.2f} "
        f"| {r.load_seconds:.0f} | {r.peak_mb:.0f} | {r.anon_mb:.0f} |"
        for r, s in rows
    ]
    table = header + "\n".join(lines) + "\n"
    (args.out / f"{stamp}.md").write_text(table, encoding="utf-8")
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
