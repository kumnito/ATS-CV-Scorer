import json
import threading
from datetime import datetime, timezone

from src.core.call_quota import ADZUNA_QUOTA_FILE_PATH, CallQuota
from src.core.budget_guard import QUOTA_FILE_PATH


class _Clock:
    def __init__(self, when: str):
        self.now = datetime.fromisoformat(when).replace(tzinfo=timezone.utc)

    def __call__(self):
        return self.now


def _quota(tmp_path, daily=3, monthly=5, when="2026-12-09T10:00:00"):
    clock = _Clock(when)
    return CallQuota(daily, monthly, tmp_path / "adzuna_quota.json", clock=clock), clock


def test_daily_limit_blocks_then_resets_the_next_day(tmp_path):
    quota, clock = _quota(tmp_path, daily=2, monthly=10)
    assert quota.check_and_increment() and quota.check_and_increment()
    assert quota.check_and_increment() is False
    assert quota.remaining() == (0, 8)
    assert quota.is_exhausted()

    clock.now = clock.now.replace(day=10)
    assert quota.remaining() == (2, 8)
    assert quota.check_and_increment() is True


def test_monthly_limit_blocks_across_days_then_resets_next_month(tmp_path):
    quota, clock = _quota(tmp_path, daily=3, monthly=4)
    for day in (9, 10):
        clock.now = clock.now.replace(day=day)
        assert quota.check_and_increment() and quota.check_and_increment()
    clock.now = clock.now.replace(day=11)
    assert quota.check_and_increment() is False
    assert quota.remaining() == (3, 0)

    clock.now = clock.now.replace(year=2027, month=1, day=1)
    assert quota.remaining() == (3, 4)


def test_counter_persisted_and_shared_through_the_file(tmp_path):
    # UI and API may run in two processes: each check re-reads the file.
    first, clock = _quota(tmp_path, daily=3, monthly=5)
    second = CallQuota(3, 5, tmp_path / "adzuna_quota.json", clock=clock)
    assert first.check_and_increment()
    assert second.check_and_increment()
    assert first.remaining() == (1, 3)
    data = json.loads((tmp_path / "adzuna_quota.json").read_text())
    assert data == {"day": "2026-12-09", "day_count": 2, "month": "2026-12", "month_count": 2}


def test_corrupt_file_starts_from_zero(tmp_path):
    (tmp_path / "adzuna_quota.json").write_text("{not json")
    quota, _ = _quota(tmp_path)
    assert quota.remaining() == (3, 5)


def test_thread_safe_reservations(tmp_path):
    quota, _ = _quota(tmp_path, daily=50, monthly=50)
    granted = []

    def worker():
        for _ in range(20):
            granted.append(quota.check_and_increment())

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(granted) == 50


def test_quota_file_lives_next_to_the_claude_quota():
    assert ADZUNA_QUOTA_FILE_PATH.parent == QUOTA_FILE_PATH.parent
    assert ADZUNA_QUOTA_FILE_PATH.name == "adzuna_quota.json"


def test_default_limits_keep_a_margin_on_the_trial_plan():
    from src.core.config import Settings

    cfg = Settings(_env_file=None)
    # Trial Access: 1 500 calls a month.
    assert cfg.adzuna_monthly_call_limit <= 0.9 * 1500
    assert cfg.adzuna_daily_call_limit * 30 <= cfg.adzuna_monthly_call_limit
