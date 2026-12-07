"""Polling a job, and pacing edits per chat. No Telegram, no network, no real waiting."""

import pytest

from bot.api_client import ApiError, JobState, JobView
from bot.job_watch import MAX_POLL_FAILURES, JobTimeout, watch_job
from bot.limits import UserRateLimiter
from bot.throttle import EditThrottle
from tests.bot_fakes import FakeApi


class FakeClock:
    """A clock that only moves when something sleeps on it."""

    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def job(state: JobState, text: str = "") -> JobView:
    return JobView("job-1", state, text)


async def collect(api, clock: FakeClock, timeout: float = 60) -> list[JobView]:
    return [
        j
        async for j in watch_job(
            api, "job-1", poll_interval=1, timeout=timeout, sleep=clock.sleep, clock=clock
        )
    ]


# --- watch_job -------------------------------------------------------------------------


async def test_yields_only_changes_and_ends_when_finished():
    api = FakeApi(
        [
            job(JobState.QUEUED),
            job(JobState.QUEUED),
            job(JobState.RUNNING),
            job(JobState.RUNNING, "ሰላም"),
            job(JobState.RUNNING, "ሰላም"),
            job(JobState.DONE, "ሰላም ለዓለም"),
        ]
    )
    clock = FakeClock()

    seen = await collect(api, clock)

    assert [(j.state, j.text) for j in seen] == [
        (JobState.QUEUED, ""),
        (JobState.RUNNING, ""),
        (JobState.RUNNING, "ሰላም"),
        (JobState.DONE, "ሰላም ለዓለም"),
    ]
    assert clock.sleeps == [1, 1, 1, 1, 1]  # One poll per interval, none after the end.


async def test_rides_out_brief_api_outages():
    blip = ApiError("unavailable", "ConnectError")
    api = FakeApi([job(JobState.RUNNING), blip, blip, job(JobState.DONE, "ሰላም")])
    seen = await collect(api, FakeClock())
    assert seen[-1].text == "ሰላም"


async def test_gives_up_after_repeated_failures():
    blip = ApiError("unavailable", "ConnectError")
    api = FakeApi([blip] * MAX_POLL_FAILURES)
    with pytest.raises(ApiError, match="unavailable"):
        await collect(api, FakeClock())


async def test_a_permanent_error_is_not_retried():
    api = FakeApi([ApiError("job_not_found", "gone", status=404), job(JobState.DONE)])
    with pytest.raises(ApiError, match="job_not_found"):
        await collect(api, FakeClock())


async def test_times_out_on_a_job_that_never_finishes():
    clock = FakeClock()
    with pytest.raises(JobTimeout):
        await collect(FakeApi([job(JobState.QUEUED)]), clock, timeout=5)
    assert clock.now == pytest.approx(105)


# --- EditThrottle ----------------------------------------------------------------------


async def test_first_edit_in_a_chat_goes_at_once():
    clock = FakeClock()
    throttle = EditThrottle(1.0, clock=clock, sleep=clock.sleep)
    await throttle.wait(chat_id=1)
    assert clock.sleeps == []


async def test_edits_in_one_chat_are_spaced_by_the_interval():
    clock = FakeClock()
    throttle = EditThrottle(1.0, clock=clock, sleep=clock.sleep)
    times = []
    for _ in range(3):
        await throttle.wait(chat_id=1)
        times.append(clock.now)
    assert times == [100.0, 101.0, 102.0]


async def test_callers_waiting_together_get_separate_slots():
    # Two jobs in one chat ask at the same moment: the second waits one interval more.
    clock = FakeClock()
    throttle = EditThrottle(1.0, clock=clock, sleep=lambda s: _record(clock, s))
    await throttle.wait(chat_id=1)
    await throttle.wait(chat_id=1)
    await throttle.wait(chat_id=1)
    assert clock.sleeps == [1.0, 2.0]


async def _record(clock: FakeClock, seconds: float) -> None:
    clock.sleeps.append(seconds)  # Time does not move: both callers asked "at once".


async def test_chats_do_not_wait_for_each_other():
    clock = FakeClock()
    throttle = EditThrottle(1.0, clock=clock, sleep=clock.sleep)
    await throttle.wait(chat_id=1)
    await throttle.wait(chat_id=2)
    assert clock.sleeps == []


async def test_back_off_delays_the_next_edit():
    clock = FakeClock()
    throttle = EditThrottle(1.0, clock=clock, sleep=clock.sleep)
    await throttle.wait(chat_id=1)
    throttle.back_off(chat_id=1, seconds=7)
    await throttle.wait(chat_id=1)
    assert clock.now == pytest.approx(107)


async def test_forgets_idle_chats():
    clock = FakeClock()
    throttle = EditThrottle(1.0, clock=clock, sleep=clock.sleep)
    for chat in range(1100):
        await throttle.wait(chat)
    clock.now += 10
    await throttle.wait(chat_id=-1)
    assert len(throttle._next_slot) < 1100


# --- UserRateLimiter -------------------------------------------------------------------


def test_limit_allows_n_per_window_then_says_how_long_to_wait():
    clock = FakeClock()
    limiter = UserRateLimiter(3, window_seconds=3600, clock=clock)
    for _ in range(3):
        assert limiter.try_acquire(1) is None
        clock.now += 60
    # The first note was 180 s ago, so a slot frees in 3600 - 180 s.
    assert limiter.try_acquire(1) == pytest.approx(3420)
    assert limiter.try_acquire(2) is None  # Other users are not affected.


def test_limit_window_rolls():
    clock = FakeClock()
    limiter = UserRateLimiter(1, window_seconds=3600, clock=clock)
    assert limiter.try_acquire(1) is None
    clock.now += 3599
    assert limiter.try_acquire(1) is not None
    clock.now += 1
    assert limiter.try_acquire(1) is None


def test_refused_notes_do_not_count():
    clock = FakeClock()
    limiter = UserRateLimiter(1, window_seconds=3600, clock=clock)
    limiter.try_acquire(1)
    for _ in range(5):
        clock.now += 60
        limiter.try_acquire(1)  # Refused: must not push the wait further out.
    clock.now = 100.0 + 3600
    assert limiter.try_acquire(1) is None


def test_limiter_forgets_idle_users():
    clock = FakeClock()
    limiter = UserRateLimiter(1, window_seconds=60, clock=clock)
    for user in range(5000):
        limiter.try_acquire(user)
    clock.now += 61
    limiter.try_acquire(-1)
    assert len(limiter._times) == 1
