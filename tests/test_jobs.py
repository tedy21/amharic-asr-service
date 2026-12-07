"""submit_job without HTTP: the upload use case on its own."""

import io

import pytest

from app.audio import AudioTooLarge, InvalidAudio
from app.jobs import BATCH_QUEUE, SYNC_QUEUE, JobQueues, submit_job
from app.models import Job, JobStatus


@pytest.fixture
def submit(sessions, settings, fake_redis, api_key_id):
    queues = JobQueues(fake_redis, settings.job_timeout_seconds)

    def _submit(data: bytes, queue: str = BATCH_QUEUE) -> Job:
        return submit_job(sessions, queues, settings, api_key_id, io.BytesIO(data), queue)

    return _submit


def test_saves_records_and_queues(submit, sessions, settings, fake_redis, tone):
    job = submit(tone(seconds=2).read_bytes())

    with sessions() as s:
        stored = s.get(Job, job.id)
    assert (stored.status, stored.queue) == (JobStatus.QUEUED, BATCH_QUEUE)
    assert stored.audio_seconds == pytest.approx(2, abs=0.1)
    assert stored.audio_path.startswith(str(settings.audio_dir))  # our own name
    assert JobQueues(fake_redis, 1).is_pending(stored)


def test_refused_audio_leaves_nothing_behind(submit, sessions, settings):
    with pytest.raises(InvalidAudio):
        submit(b"not audio")
    assert list(settings.audio_dir.iterdir()) == []
    with sessions() as s:
        assert s.query(Job).count() == 0


def test_sync_queue_refuses_long_audio(submit, settings, tone):
    with pytest.raises(AudioTooLarge, match="POST /v1/jobs"):
        submit(tone(seconds=31).read_bytes(), queue=SYNC_QUEUE)
    assert list(settings.audio_dir.iterdir()) == []
