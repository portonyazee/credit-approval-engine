"""In-memory fakes for ``RuleContext`` dependencies.

Spec 4.7 requires evaluator unit tests to be free of network/DB I/O.
These fakes implement the slim subset of the SQLAlchemy + redis APIs that
our evaluators actually call.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from cae.rules.contracts import RuleContext


# ---------------------------------------------------------------------------
# Redis fake
# ---------------------------------------------------------------------------


class FakeRedis:
    """Minimal async Redis stand-in supporting common ops used by CAE."""

    def __init__(self, initial: dict[str, str] | None = None) -> None:
        self._store: dict[str, str] = dict(initial or {})

    async def get(self, key: str) -> bytes | None:
        value = self._store.get(key)
        return value.encode("utf-8") if value is not None else None

    async def set(self, key: str, value: str, *, ex: int | None = None) -> None:
        self._store[key] = str(value)

    async def setex(self, key: str, seconds: int, value: str) -> None:
        self._store[key] = str(value)

    async def delete(self, *keys: str) -> int:
        deleted = 0
        for k in keys:
            if self._store.pop(k, None) is not None:
                deleted += 1
        return deleted

    async def incr(self, key: str) -> int:
        current = int(self._store.get(key, "0"))
        current += 1
        self._store[key] = str(current)
        return current

    async def expire(self, key: str, seconds: int) -> int:
        # In-memory FakeRedis doesn't model TTL; presence of the key is
        # all we need for the circuit-breaker logic.
        return 1 if key in self._store else 0

    # Test helpers ------------------------------------------------------

    @property
    def store(self) -> dict[str, str]:
        return self._store


# ---------------------------------------------------------------------------
# SQLAlchemy result fakes
# ---------------------------------------------------------------------------


class _FakeRow:
    def __init__(self, data: dict[str, Any]) -> None:
        for key, value in data.items():
            setattr(self, key, value)


class _FakeResult:
    def __init__(self, rows: list[_FakeRow]) -> None:
        self._rows = rows

    def all(self) -> list[_FakeRow]:
        return list(self._rows)

    def first(self) -> _FakeRow | None:
        return self._rows[0] if self._rows else None

    def scalars(self) -> "_FakeResult":
        return self


class FakeAsyncSession:
    """Fake AsyncSession with a programmable ``execute`` queue.

    Tests push canned responses via :meth:`add_rows`, the evaluator pulls
    them in FIFO order. The ``select`` argument is intentionally ignored,
    we trust the test to enqueue results in the same order the evaluator
    issues queries.
    """

    def __init__(self) -> None:
        self._queue: list[list[dict[str, Any]]] = []

    def add_rows(self, rows: Iterable[dict[str, Any]]) -> "FakeAsyncSession":
        self._queue.append([dict(r) for r in rows])
        return self

    async def execute(self, statement: Any, params: Any | None = None) -> _FakeResult:
        if not self._queue:
            return _FakeResult([])
        next_rows = self._queue.pop(0)
        return _FakeResult([_FakeRow(r) for r in next_rows])


# ---------------------------------------------------------------------------
# Context factory
# ---------------------------------------------------------------------------


def make_rule_context(
    *,
    nik_hash: str = "a" * 64,
    nik_last4: str = "0001",
    db: FakeAsyncSession | None = None,
    redis: FakeRedis | None = None,
    application_id: str | None = None,
    slik_snapshot: dict[str, Any] | None = None,
) -> RuleContext:
    return RuleContext(
        nik_hash=nik_hash,
        nik_last4=nik_last4,
        db=db or FakeAsyncSession(),  # type: ignore[arg-type]
        redis=redis or FakeRedis(),  # type: ignore[arg-type]
        application_id=application_id,
        slik_snapshot=slik_snapshot,
    )


__all__ = ["FakeAsyncSession", "FakeRedis", "make_rule_context"]
