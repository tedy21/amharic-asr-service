# Decisions

One entry per design choice: what we chose, what we rejected, and why. Newest first.

## 2026-12-03 · Chunk size by measurement; worker CPU settings in code

128 s file (12 FLEURS dev clips joined), MMS int8, normalized:

| Chunking | Chunks | CER | WER | RTF |
| --- | --- | --- | --- | --- |
| none (whole file) | 1 | 41.3% | 74.2% | 0.81 |
| blind cuts every 30 s | 5 | 13.9% | 39.0% | 0.36 |
| quiet-point cuts ~10 s | 13 | 12.3% | 40.7% | 0.31 |
| quiet-point cuts ~15 s | 9 | 9.2% | 30.8% | 0.31 |
| **quiet-point cuts ~20 s** | **6** | **9.0%** | **30.2%** | **0.35** |
| quiet-point cuts ~30 s | 5 | 11.0% | 32.4% | 0.34 |

Kept 20 s. MMS falls apart on long input (CER 41% in one pass), and cutting at the
quietest point beats cutting blind (11.0% vs 13.9% at 30 s). `MMSTranscriber` itself now
uses the same quiet-point chunks, so the CLI and the evaluation script get them too
(before, they cut blindly every 30 s).

Worker CPU limits moved from the shell (`OMP_NUM_THREADS=3 nice -n 10`) into settings,
`WORKER_THREADS=3` and `WORKER_NICE=10`, applied by `worker.main` before the model loads.
Checked: PyTorch reports 3 threads; workers run at nice 10.

Load-test numbers on this laptop vary with free memory: with other apps open, two MMS
workers push it into swap. Same code, three runs: submit p95 254 / 914 / 353 ms, speed
3.7x / 2.1x / 2.2x real time, **0 failures every time**. The first job after a pause is
slowest (model pages come back from swap). A dedicated server with 4 to 8 GB for the
workers will not have this problem; re-measure there in Phase 5.

Tests now also cover the real RQ path (SimpleWorker, scheduler-delayed retries, sync
queue first, Redis down at submit), two workers racing for one job, and run on
PostgreSQL as well as SQLite (`TEST_DATABASE_URL`).

## 2026-12-03 · Phase 3: jobs, workers and recovery

- **The database is the source of truth.** A job is a row in PostgreSQL; Redis/RQ only carries
  "work on job X" messages. If Redis loses them (restart, or the API could not reach it at
  submit), maintenance finds queued jobs with no live message and re-sends them. Redis also
  runs with AOF so messages usually survive anyway.
- **Every worker write is conditional** on (id, attempts, status). A worker whose job was
  deleted, or handed to another worker, matches no row and stops. Duplicate messages are
  therefore harmless, and no "exactly once" machinery is needed.
- **Retries:** our own, not RQ's: up to 3 retries (4 attempts) with 10/30/60 s delays, then
  `failed` with a reason. Bad audio fails at once (a retry would not help). A worker that dies
  mid-job (no heartbeat for 5 min) is reaped by maintenance and counts as an attempt.
- **Chunking:** audio is cut into ~20 s chunks at the quietest 50 ms within ±5 s of each
  boundary (no VAD model yet). Segments are saved after each chunk: that is the partial result
  the Telegram bot will show, and the heartbeat. Memory stays flat for 5-minute files.
- **Two queues:** `sync` (someone is waiting on `/v1/transcribe`) is served before `batch`.
- **SimpleWorker** (no fork per job), so each worker loads the model once, not per job.
- **Rate limit counts submissions only.** Polling a job once a second would otherwise use up
  60/min on its own.
- **Workers get `OMP_NUM_THREADS=3` and `nice -n 10`.** By default each PyTorch process uses
  every core: two workers on 8 cores starved the API, and submit p95 rose to 1.6 s. Capping
  threads and lowering worker priority brought it to 254 ms and also raised throughput.
- **Times are naive UTC** in the database, so SQLite (tests) and PostgreSQL behave the same.
  The API adds `+00:00` when it returns them.

Load test (10 FLEURS clips at once, 112 s of audio, 2 workers, laptop with 8 cores):

| Workers | Failures | Submit p50 / p95 | Wall time | Speed |
| --- | --- | --- | --- | --- |
| default threads | 0 | 604 / 629 ms | 49.2 s | 2.3x real time |
| 3 threads each | 0 | 1554 / 1589 ms | 38.3 s | 2.9x |
| **3 threads, `nice -n 10`** | **0** | **226 / 254 ms** | **30.0 s** | **3.7x** |

Submit alone (no workers running), 10 at once: 150 to 230 ms.
Crash test: killed a worker (`kill -9`) 2 chunks into a 128 s job; maintenance re-queued it,
another worker finished it on attempt 2 with all 128 s transcribed.

## 2026-12-03 · Phase 2 API choices

- **Keys:** `amh_` + 256 random bits, stored as SHA-256 with a 12-character display prefix.
  Rejected bcrypt/argon2: they protect guessable passwords; a random 256-bit key cannot be
  guessed, so slow hashing would only add latency to every request.
- **Auth before the upload:** `/v1/transcribe` reads the form itself after the key check.
  Declaring `file: UploadFile` would make FastAPI read the whole body before dependencies
  run, so a client with no key could still make us receive 25 MB.
- **Upload limit while streaming:** an ASGI middleware rejects a Content-Length over the limit
  before reading, and otherwise counts bytes as they arrive and stops at the limit, so
  chunked uploads are capped too.
- **Rate limit:** fixed one-minute window in Redis (`INCR` + `EXPIRE`). It can allow up to 2x
  the limit across a window boundary; a sliding window is the upgrade if that ever matters.
  If Redis is down it **fails open** (logs a warning, allows the request): a cache outage
  should not take the API down, and keys are few and known.
- **Database:** SQLAlchemy with SQLite for now; Phase 3 switches `DATABASE_URL` to PostgreSQL
  and replaces `create_all` with Alembic.
- **Model in the API process (temporary):** loaded once at startup, one transcription at a
  time behind a lock. Phase 3 moves it to RQ workers.
- **Sync limit:** audio over 30 s on `/v1/transcribe` returns 413 `file_too_large`, like the
  25 MB and 5-minute limits.

Checked end to end: curl upload of the 5.3 s voice note returned the transcript in 1.7 s.

## 2026-12-03 · First real voice note: works, but less accurate than FLEURS

One 5.3 s phone recording (Opus .ogg, 48 kHz) through `mms-int8`:
CER 17.8% / WER 50% normalized (22.9% / 75% raw), RTF 0.17, model load about 20 s.

| Reference | MMS output |
| --- | --- |
| ዛሬ ይህ አደራ በእኛ እጅ ነው። ማወቅ፣ ማክበርና መጠበቅ የእኛ ድርሻ ነው። | ዛሬ ይህ አደራበኛአጅ ነው ማወቅ ማክበርና መጠበቄ ኛ ድሻ ነው |

Errors: three words run together (አደራ በእኛ እጅ → አደራበኛአጅ), a wrong vowel order
(መጠበቅ → መጠበቄ) and dropped syllables (የእኛ ድርሻ → ኛ ድሻ). CER is 2.6x the FLEURS
figure. One clip is not a measurement, so the model choice stands, but FLEURS numbers are
optimistic for voice notes. Phase 6's test set must include real phone notes.

## 2026-12-02 · v1 model: MMS-1B int8

| Model (20 FLEURS dev clips) | WER norm | CER norm | RTF | Real memory |
| --- | --- | --- | --- | --- |
| Whisper small | 133.0% | 122.7% | 1.56 | ~1.4 GB |
| Whisper small fine-tuned on Common Voice (chappM v2), int8 | 58.7% | 20.3% | 0.91 | 0.6 GB |
| MMS-1B fp32 | 23.7% | 6.6% | 1.51 | not measured separately |
| **MMS-1B int8** | **23.0%** | **6.8%** | **0.46** | **~1.4 GB** |

Chosen: MMS-1B int8. It has 3x fewer character errors than the next best and is the fastest.
Rejected: the fine-tuned Whisper. It is lighter, but its RTF of 0.91 leaves no headroom and
its accuracy is far behind. It stays the best Whisper-family base for Phase 6 fine-tuning.
Skipped: daswer123/whisper-small-amharic-ct2 (no license; its own card says "very bad").

Cost of this choice: about 1.4 GB per worker, so 2 workers need a 4 GB VPS at minimum.
Caveat: FLEURS is clean read speech. Confirm on real phone voice notes before Phase 2 ends.
CER is the main metric for Amharic: one wrong letter or space in a long word with attached
affixes counts as a whole wrong word in WER.

## 2026-12-02 · MMS int8: 3.3x faster, same accuracy

`mms-int8` (torch dynamic quantization of Linear layers): WER 23.0% / CER 6.8% normalized
vs 23.7% / 6.6% for fp32, a difference well inside the noise of 20 clips. RTF 0.46 vs
1.51, so it now meets the RTF ≤ 1.0 target with room to spare.

Memory needed care to read. `ru_maxrss` showed 8.3 GB peak, but most of that is the
3.8 GB fp32 safetensors file, memory-mapped and kept mapped by transformers. Those pages
are clean and file-backed: the kernel drops them under pressure. Real memory (RssAnon)
is about 1.4 GB. The evaluator now reports both "Peak MB" and "Anon MB".
Quantizing with `inplace=True` avoids an extra full model copy during load.

Open items: `torch.ao.quantization` is deprecated (successor: `torchao`); and a saved
pre-quantized checkpoint would remove the fp32 file and the 40 s quantize step at startup.
Do this when packaging the worker (Phase 5), not now.

## 2026-12-02 · MMS baseline: accurate, too slow and too big as-is

Same 20 clips: WER 38.7% raw / 23.7% normalized, CER 10.4% raw / 6.6% normalized,
RTF 1.51, peak 3.6 GB RAM (fp32 on CPU). Normalization helps a lot here: MMS often writes
ሕ where the reference has ህ (same sound), and splits or joins attached words (ለውትድር ናም).
The 259 s load time includes the first-time 3.9 GB download. MMS is the accuracy leader
but misses RTF ≤ 1.0; next try int8 quantization before ruling it in or out.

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
