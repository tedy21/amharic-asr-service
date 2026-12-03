import fakeredis
import pytest
import redis

from app.auth import (
    KEY_PREFIX,
    RateLimiter,
    create_key,
    find_active_key,
    generate_key,
    hash_key,
    list_keys,
    revoke_key,
)
from app.models import make_session_factory
from scripts.manage_keys import main as manage_keys


@pytest.fixture
def sessions(tmp_path):
    return make_session_factory(f"sqlite:///{tmp_path}/keys.db")


def test_generated_keys_are_unique_and_prefixed():
    keys = {generate_key() for _ in range(100)}
    assert len(keys) == 100
    assert all(k.startswith(KEY_PREFIX) and len(k) == len(KEY_PREFIX) + 43 for k in keys)


def test_hash_is_sha256_hex():
    assert hash_key("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_plain_key_is_never_stored(sessions):
    with sessions() as s:
        key, plain = create_key(s, "bot", 60)
        assert key.key_hash == hash_key(plain)
        assert plain not in (key.key_hash, key.key_prefix)
        assert plain.startswith(key.key_prefix)


def test_find_and_revoke(sessions):
    with sessions() as s:
        key, plain = create_key(s, "bot", 60)
        assert find_active_key(s, plain).id == key.id
        assert find_active_key(s, plain + "x") is None
        assert revoke_key(s, key.id) is True
        assert revoke_key(s, key.id) is False  # already revoked
        assert revoke_key(s, 999) is False
        assert find_active_key(s, plain) is None
        assert list_keys(s)[0].revoked_at is not None


def test_rate_limiter_window():
    limiter = RateLimiter(fakeredis.FakeRedis())
    t = 60 * 16_667 + 20.0  # 20 s into a one-minute window
    assert [limiter.hit(1, 2, now=t) for _ in range(2)] == [None, None]
    assert limiter.hit(1, 2, now=t) == 40  # seconds until the window resets
    assert limiter.hit(2, 2, now=t) is None  # other keys have their own counter
    assert limiter.hit(1, 2, now=t + 40) is None  # next window


def test_rate_limiter_fails_open_when_redis_is_down():
    broken = redis.Redis(host="127.0.0.1", port=1, socket_connect_timeout=0.1)
    assert RateLimiter(broken).hit(1, 1) is None


def test_manage_keys_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/cli.db")

    assert manage_keys(["list"]) == 0
    assert "No keys yet" in capsys.readouterr().out

    assert manage_keys(["create", "--name", "bot", "--rate-limit", "5"]) == 0
    plain = capsys.readouterr().out.strip().splitlines()[-1]
    assert plain.startswith(KEY_PREFIX)

    assert manage_keys(["list"]) == 0
    listing = capsys.readouterr().out
    assert "bot" in listing and "5/min" in listing and "active" in listing
    assert plain not in listing

    assert manage_keys(["revoke", "1"]) == 0
    assert manage_keys(["revoke", "1"]) == 1
    assert manage_keys(["list"]) == 0
    assert "revoked" in capsys.readouterr().out
