# Decisions

One entry per design choice: what we chose, what we rejected, and why. Newest first.

## 2026-12-02 · Whisper small baseline: not usable as-is

20 FLEURS dev clips: WER 116.7% raw, CER 122.7%, RTF 1.56 on CPU (int8). The output is
phonetically close but written in Latin or Hebrew script, not Ge'ez. Normalized WER is
higher than raw because hallucinated punctuation splits into extra words. Next: MMS and
an Amharic fine-tuned Whisper.

Also: faster-whisper is given decoded samples rather than a file path, because its PyAV
decoder breaks with the installed PyAV version and our audio is already 16 kHz WAV.

## 2026-12-02 · Normalization rule set v1

Map the homophone families ሐ, ኀ → ሀ; ሠ → ሰ; ዐ → አ; ፀ → ጸ (all 7 orders), remove punctuation,
collapse spaces. Numbers are left alone for now. WER is always reported both raw and
normalized, so our numbers stay comparable with published results that use neither.
Changing the rules means re-running every baseline.

## 2026-12-02 · Pick the model by measurement, behind one interface

Whisper small is the v1.0 default, but its Amharic accuracy is weak. Phase 1 compares
Whisper small, MMS-1B (Amharic adapter) and an Amharic fine-tuned Whisper on the same
20 clips. MMS is a CTC model that faster-whisper cannot run, so all models sit behind
`Transcriber.transcribe(path) -> TranscriptResult`, and tests use a `FakeTranscriber`.

## 2026-12-02 · Smoke set from FLEURS dev, not test

Model choice is tuned on the dev split; the test split is kept for the final reported numbers.
Otherwise we would be picking the model on the data we report on.

## 2026-12-02 · uv and ruff

uv for dependencies (lock file, fast installs, CPU-only torch index). `ruff format`
replaces black, so one tool covers lint and format.
