"""Download a small Amharic clip set from Google FLEURS (am_et) for the Phase 1 smoke test.

    uv run python scripts/fetch_fleurs.py --split dev --n 20 --out data/smoke

FLEURS is licensed CC-BY-4.0 (check https://huggingface.co/datasets/google/fleurs
before publishing anything built from it). Uses the dev split by default so the
test split stays untouched for final reporting.

The audio tarball is streamed and the download stops once N clips are found, so
only a few MB are fetched. Tar member paths are never used to build output paths:
only file names that also appear in the official TSV are written.
"""

from __future__ import annotations

import argparse
import csv
import re
import tarfile
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/am_et"
SAFE_NAME = re.compile(r"^\d+\.wav$")


def fetch_transcripts(split: str) -> dict[str, str]:
    """file name -> raw transcription (column 3 of the FLEURS TSV)."""
    with urllib.request.urlopen(f"{BASE}/{split}.tsv", timeout=60) as resp:
        text = resp.read().decode("utf-8")
    refs: dict[str, str] = {}
    for line in text.splitlines():
        cols = line.split("\t")
        if len(cols) >= 3 and SAFE_NAME.match(cols[1]):
            refs.setdefault(cols[1], cols[2])
    return refs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch FLEURS Amharic clips")
    parser.add_argument("--split", default="dev", choices=["dev", "test", "train"])
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("data/smoke"))
    args = parser.parse_args(argv)

    refs = fetch_transcripts(args.split)
    print(f"{len(refs)} transcripts in {args.split}.tsv")
    audio_dir = args.out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    found: list[tuple[str, str]] = []
    with (
        urllib.request.urlopen(f"{BASE}/audio/{args.split}.tar.gz", timeout=60) as resp,
        tarfile.open(fileobj=resp, mode="r|gz") as tar,
    ):
        for member in tar:
            name = Path(member.name).name
            if not member.isfile() or name not in refs or not SAFE_NAME.match(name):
                continue
            src = tar.extractfile(member)
            if src is None:
                continue
            (audio_dir / name).write_bytes(src.read())
            found.append((name, refs[name]))
            print(f"  {len(found)}/{args.n} {name}")
            if len(found) >= args.n:
                break

    manifest = args.out / "manifest.tsv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE)
        w.writerow(["path", "reference"])
        for name, ref in found:
            w.writerow([f"audio/{name}", ref])
    print(f"Wrote {len(found)} clips and {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
