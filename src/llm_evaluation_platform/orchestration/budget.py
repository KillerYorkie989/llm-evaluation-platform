"""Shared experiment budget for generation, judge, pairwise and retry requests.

A BudgetLedger belongs to a budget group. Several experiments (for example smoke tests and the
main run) can share a group, so their combined spending is enforced together. Every dispatch first
reserves one request and a worst-case cost ceiling, under a lock, against:

- the group's combined request cap,
- the group's combined estimated-cost cap,
- the group's per-provider estimated-cost cap (optional).

On settlement the reservation becomes usage. Unknown cost (missing prices or token counts) and
failed calls are charged at the reserved ceiling, never as zero. Usage is persisted per group,
kind and provider after every settlement.

All limits are scheduling controls over ESTIMATES. They are not provider billing guarantees.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llm_evaluation_platform.persistence.db import Store

KINDS = ("generation", "judge", "pairwise")


class BudgetExhausted(RuntimeError):
    """A request was refused because a budget limit would be exceeded."""


@dataclass
class Reservation:
    kind: str
    provider: str
    cost_ceiling_usd: float


@dataclass
class _Usage:
    requests: int = 0
    cost_usd: float = 0.0


class BudgetLedger:
    def __init__(
        self,
        max_requests: int,
        max_cost_usd: float,
        max_provider_cost_usd: float | None = None,
    ) -> None:
        if max_requests < 1 or max_cost_usd < 0:
            raise ValueError("max_requests must be >= 1 and max_cost_usd must be >= 0")
        if max_provider_cost_usd is not None and max_provider_cost_usd < 0:
            raise ValueError("max_provider_cost_usd must be >= 0")
        self.max_requests = max_requests
        self.max_cost_usd = max_cost_usd
        self.max_provider_cost_usd = max_provider_cost_usd
        self._usage: dict[tuple[str, str], _Usage] = {}  # (kind, provider) -> usage
        self._reserved: list[Reservation] = []
        self._lock = asyncio.Lock()
        self._store: Store | None = None
        self._group: str | None = None
        self.refusals = 0

    # persistence -----------------------------------------------------------
    def bind(self, store: Store, group_id: str) -> None:
        """Attach to a budget group and load usage already recorded for it."""
        self._store = store
        self._group = group_id
        for row in store.get_budget_usage(group_id):
            self._usage[(row["kind"], row["provider"])] = _Usage(row["requests"], row["cost_usd"])

    def _persist(self, kind: str, provider: str) -> None:
        if self._store is not None and self._group is not None:
            u = self._usage[(kind, provider)]
            self._store.upsert_budget_usage(self._group, kind, provider, u.requests, u.cost_usd)

    # accounting ------------------------------------------------------------
    @property
    def settled_requests(self) -> int:
        return sum(u.requests for u in self._usage.values())

    @property
    def settled_cost_usd(self) -> float:
        return sum(u.cost_usd for u in self._usage.values())

    def _provider_settled(self, provider: str) -> float:
        return sum(u.cost_usd for (k, p), u in self._usage.items() if p == provider)

    def _provider_reserved(self, provider: str) -> float:
        return sum(r.cost_ceiling_usd for r in self._reserved if r.provider == provider)

    @property
    def reserved_requests(self) -> int:
        return len(self._reserved)

    @property
    def reserved_cost_usd(self) -> float:
        return sum(r.cost_ceiling_usd for r in self._reserved)

    @property
    def stopped(self) -> bool:
        return self.refusals > 0

    def summary(self) -> dict[str, Any]:
        by_kind_provider: dict[str, Any] = {}
        for (kind, provider), u in sorted(self._usage.items()):
            by_kind_provider.setdefault(kind, {})[provider] = {
                "requests": u.requests,
                "estimated_cost_usd": round(u.cost_usd, 8),
            }
        providers = sorted({p for (_, p) in self._usage})
        return {
            "group": self._group,
            "limits": {
                "max_requests": self.max_requests,
                "max_estimated_cost_usd": self.max_cost_usd,
                "max_estimated_cost_per_provider_usd": self.max_provider_cost_usd,
            },
            "by_kind": by_kind_provider,
            "by_provider_cost_usd": {p: round(self._provider_settled(p), 8) for p in providers},
            "total_requests": self.settled_requests,
            "total_estimated_cost_usd": round(self.settled_cost_usd, 8),
            "refused_requests": self.refusals,
        }

    # reservation protocol ----------------------------------------------------
    async def reserve(
        self, kind: str, provider: str, cost_ceiling_usd: float
    ) -> Reservation | None:
        """Reserve one request and its cost ceiling, or return None if any limit would break."""
        if kind not in KINDS:
            raise ValueError(f"unknown budget kind: {kind}")
        async with self._lock:
            if self.settled_requests + self.reserved_requests + 1 > self.max_requests:
                self.refusals += 1
                return None
            if (
                self.settled_cost_usd + self.reserved_cost_usd + cost_ceiling_usd
                > self.max_cost_usd
            ):
                self.refusals += 1
                return None
            if self.max_provider_cost_usd is not None:
                prov_total = (
                    self._provider_settled(provider)
                    + self._provider_reserved(provider)
                    + cost_ceiling_usd
                )
                if prov_total > self.max_provider_cost_usd:
                    self.refusals += 1
                    return None
            res = Reservation(kind, provider, cost_ceiling_usd)
            self._reserved.append(res)
            return res

    async def settle(self, reservation: Reservation, actual_cost_usd: float | None) -> None:
        """Turn a reservation into usage. Unknown cost is charged at the ceiling."""
        async with self._lock:
            self._reserved.remove(reservation)
            charged = reservation.cost_ceiling_usd if actual_cost_usd is None else actual_cost_usd
            key = (reservation.kind, reservation.provider)
            u = self._usage.setdefault(key, _Usage())
            u.requests += 1
            u.cost_usd += charged
            self._persist(*key)

    async def release(self, reservation: Reservation) -> None:
        """Free a reservation that was never dispatched. No usage is recorded."""
        async with self._lock:
            self._reserved.remove(reservation)
