"""Worker: queued -> running -> done; retries; failed after the last retry; stops when the
job is deleted or reassigned."""

from pathlib import Path

from rq.job import Job as RqJob
from sqlalchemy import select, update

from app.job_lifecycle import can_retry
from app.jobs import JobQueues
from app.models import Job, JobStatus, UsageEvent
from app.transcriber import FakeTranscriber, Segment, TranscriptResult
from worker.tasks import process_job, run_job


def load(sessions, job_id) -> Job:
    with sessions() as s:
        return s.get(Job, job_id)


class FlakyTranscriber:
    """Fails the first `failures` calls, then works."""

    name = "flaky"

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.fake = FakeTranscriber()

    def transcribe(self, wav_path: Path) -> TranscriptResult:
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError("temporary failure")
        return self.fake.transcribe(wav_path)


def test_job_runs_to_done(worker_ctx, sessions, make_job):
    job = make_job(seconds=2)
    run_job(str(job.id))  # the RQ entry point

    done = load(sessions, job.id)
    assert done.status == JobStatus.DONE
    assert done.result_text == "ሰላም ለዓለም"
    assert done.segments[0]["end"] > 1.9
    assert done.attempts == 1
    assert done.model == "fake"
    assert done.started_at <= done.finished_at
    assert done.audio_path is None
    assert not Path(job.audio_path).exists()  # audio is deleted right after transcription

    with sessions() as s:
        usage = s.scalars(select(UsageEvent)).all()
    assert [(u.job_id, u.audio_seconds) for u in usage] == [(job.id, 2)]


def test_long_audio_is_transcribed_in_chunks_with_partial_results(worker_ctx, sessions, make_job):
    seen_while_running = []

    class Watching(FakeTranscriber):
        def transcribe(self, wav_path):
            current = load(sessions, job.id)
            seen_while_running.append((current.status, len(current.segments)))
            return super().transcribe(wav_path)

    worker_ctx.transcriber = Watching()
    worker_ctx.settings = type(worker_ctx.settings)(
        **{**worker_ctx.settings.__dict__, "chunk_seconds": 10.0}
    )
    job = make_job(seconds=31)
    process_job(worker_ctx, job.id)

    done = load(sessions, job.id)
    assert done.status == JobStatus.DONE
    assert len(done.segments) == 3  # about 10 s each, cut within +/- 5 s
    starts = [seg["start"] for seg in done.segments]
    assert starts == sorted(starts) and starts[0] == 0.0
    assert done.segments[-1]["end"] > 30.5
    # Each chunk saw the segments of the chunks before it: that is the partial result.
    assert seen_while_running == [("running", 0), ("running", 1), ("running", 2)]


def test_retry_then_success(worker_ctx, sessions, make_job, fake_redis):
    worker_ctx.transcriber = FlakyTranscriber(failures=1)
    job = make_job()

    process_job(worker_ctx, job.id)
    retrying = load(sessions, job.id)
    assert retrying.status == JobStatus.QUEUED
    assert retrying.attempts == 1
    assert "Attempt 1 failed" in retrying.error
    # The retry is scheduled in Redis as the message for attempt 2.
    msg = RqJob.fetch(JobQueues.message_id(retrying), connection=fake_redis)
    assert msg.get_status() == "scheduled"
    assert Path(job.audio_path).exists()  # kept for the retry

    process_job(worker_ctx, job.id)
    done = load(sessions, job.id)
    assert done.status == JobStatus.DONE
    assert done.attempts == 2
    assert done.error is None


def test_failed_after_three_retries(worker_ctx, sessions, make_job):
    worker_ctx.transcriber = FlakyTranscriber(failures=100)
    job = make_job()

    statuses = []
    for _ in range(5):
        process_job(worker_ctx, job.id)
        statuses.append(load(sessions, job.id).status)

    # 1 attempt + 3 retries, then failed; the 5th run finds nothing to do.
    assert statuses == ["queued", "queued", "queued", "failed", "failed"]
    failed = load(sessions, job.id)
    assert failed.attempts == 4
    assert failed.error == "Transcription failed after 4 attempts"
    assert not Path(job.audio_path).exists()
    with sessions() as s:
        assert s.scalars(select(UsageEvent)).all() == []


def test_bad_audio_fails_without_retry(worker_ctx, sessions, make_job):
    job = make_job()
    Path(job.audio_path).write_bytes(b"not audio")
    process_job(worker_ctx, job.id)
    failed = load(sessions, job.id)
    assert failed.status == JobStatus.FAILED
    assert failed.attempts == 1
    assert "ffmpeg" in failed.error


def test_job_deleted_while_running_stops_quietly(worker_ctx, sessions, make_job):
    class Deleting(FakeTranscriber):
        def transcribe(self, wav_path):
            with sessions() as s:
                s.delete(s.get(Job, job.id))
                s.commit()
            return super().transcribe(wav_path)

    worker_ctx.transcriber = Deleting()
    job = make_job()
    process_job(worker_ctx, job.id)
    assert load(sessions, job.id) is None
    with sessions() as s:
        assert s.scalars(select(UsageEvent)).all() == []


def test_reassigned_job_is_not_overwritten(worker_ctx, sessions, make_job):
    # Maintenance thought this worker was dead and gave the job to another one
    # (attempts went up). The first worker must not write its result.
    class Overtaken(FakeTranscriber):
        def transcribe(self, wav_path):
            with sessions() as s:
                s.execute(update(Job).where(Job.id == job.id).values(attempts=Job.attempts + 1))
                s.commit()
            return TranscriptResult("stale", [Segment(0, 1, "stale")], "fake")

    worker_ctx.transcriber = Overtaken()
    job = make_job()
    process_job(worker_ctx, job.id)
    current = load(sessions, job.id)
    assert current.status == JobStatus.RUNNING
    assert current.result_text is None


def test_only_queued_jobs_are_claimed(worker_ctx, sessions, make_job):
    job = make_job(status=JobStatus.DONE, result_text="already done")
    process_job(worker_ctx, job.id)
    assert load(sessions, job.id).result_text == "already done"
    assert load(sessions, job.id).attempts == 0


def test_missing_audio_file_stops(worker_ctx, sessions, make_job):
    job = make_job()
    Path(job.audio_path).unlink()
    process_job(worker_ctx, job.id)
    failed = load(sessions, job.id)
    assert (failed.status, failed.error) == (JobStatus.FAILED, "Audio file is missing")


def test_retry_rule():
    # attempts counts the first try; max_retries the extra ones (3 -> 4 tries in total).
    assert [can_retry(n, max_retries=3) for n in (1, 2, 3, 4)] == [True, True, True, False]
    assert can_retry(1, max_retries=0) is False
