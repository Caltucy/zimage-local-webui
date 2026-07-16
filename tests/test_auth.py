from datetime import datetime, timedelta, timezone

from app.auth import LoginRateLimiter, hash_password, verify_password


def test_password_hash_round_trip_and_wrong_password():
    encoded = hash_password("correct horse battery staple")

    assert encoded.startswith("scrypt$")
    assert verify_password("correct horse battery staple", encoded)
    assert not verify_password("wrong", encoded)


def test_login_rate_limiter_blocks_sixth_attempt_for_one_minute():
    limiter = LoginRateLimiter(max_attempts=5, window_seconds=60)
    now = datetime(2026, 7, 16, tzinfo=timezone.utc)

    for _ in range(5):
        assert limiter.allow("192.168.1.20", now)

    assert not limiter.allow("192.168.1.20", now)
    assert limiter.allow("192.168.1.20", now + timedelta(seconds=61))

