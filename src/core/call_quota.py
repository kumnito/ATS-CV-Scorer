"""Daily and monthly call quota for a third-party API (Adzuna), persisted on disk.

Modelled on budget_guard: thread-safe, counter kept in a JSON file next to the
Claude quota file (CLAUDE_QUOTA_FILE's directory), shared by every entry point
of the process (Gradio UI, REST API).

Adzuna account in Trial Access (2026-12-09): 1 500 calls per month, no daily
limit announced (the next paid plan: 5 000 per month, 500 per day). Defaults
keep a 10 % margin for local use with the same key (benchmarks, make run),
which this counter does not see: 1 350 per month, spread evenly, 45 per day.

Known limits:
- the counter only sees the calls of its own host: local runs with the same
  key consume the provider's quota without being counted here (hence the margin);
- the file lives in /tmp on the Space: a rebuild or restart resets it, like the
  Claude quota;
- periods are calendar days and months in UTC; Adzuna's own month may start
  on another day: the margin covers the overlap.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from src.core.budget_guard import QUOTA_FILE_PATH

ADZUNA_QUOTA_FILE_PATH = QUOTA_FILE_PATH.parent / "adzuna_quota.json"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class CallQuota:
    """Reserve one call slot if both the daily and the monthly limits allow it."""

    def __init__(
        self,
        daily_limit: int,
        monthly_limit: int,
        path: Path,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._daily_limit = daily_limit
        self._monthly_limit = monthly_limit
        self._path = path
        self._clock = clock
        self._lock = threading.Lock()
        self._state = self._load()

    # ── persistence ────────────────────────────────────────────────────────

    def _load(self) -> dict:
        try:
            data = json.loads(self._path.read_text())
            return {
                "day": str(data.get("day", "")),
                "day_count": int(data.get("day_count", 0)),
                "month": str(data.get("month", "")),
                "month_count": int(data.get("month_count", 0)),
            }
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return {"day": "", "day_count": 0, "month": "", "month_count": 0}

    def _save(self) -> None:
        try:
            self._path.write_text(json.dumps(self._state))
        except OSError:
            pass

    def _roll(self) -> None:
        """Re-read the file (the UI and the API may run in two processes), then
        reset the counters whose period has ended. Call with the lock held."""
        self._state = self._load()
        now = self._clock()
        day, month = now.strftime("%Y-%m-%d"), now.strftime("%Y-%m")
        if self._state["day"] != day:
            self._state["day"], self._state["day_count"] = day, 0
        if self._state["month"] != month:
            self._state["month"], self._state["month_count"] = month, 0

    # ── public API ─────────────────────────────────────────────────────────

    def check_and_increment(self) -> bool:
        """Atomically check both limits and reserve one call."""
        with self._lock:
            self._roll()
            if (
                self._state["day_count"] >= self._daily_limit
                or self._state["month_count"] >= self._monthly_limit
            ):
                return False
            self._state["day_count"] += 1
            self._state["month_count"] += 1
            self._save()
            return True

    def remaining(self) -> tuple[int, int]:
        """(calls left today, calls left this month)."""
        with self._lock:
            self._roll()
            return (
                max(0, self._daily_limit - self._state["day_count"]),
                max(0, self._monthly_limit - self._state["month_count"]),
            )

    def is_exhausted(self) -> bool:
        return min(self.remaining()) == 0

    @property
    def daily_limit(self) -> int:
        return self._daily_limit

    @property
    def monthly_limit(self) -> int:
        return self._monthly_limit


_adzuna_quota: CallQuota | None = None


def adzuna_quota() -> CallQuota:
    """Process-wide Adzuna quota (limits from Settings), shared by UI and API."""
    global _adzuna_quota
    if _adzuna_quota is None:
        from src.core.config import settings

        _adzuna_quota = CallQuota(
            settings.adzuna_daily_call_limit,
            settings.adzuna_monthly_call_limit,
            ADZUNA_QUOTA_FILE_PATH,
        )
    return _adzuna_quota
