"""The limits a run has to stay inside.

The course's lesson 3.4 sets three of them: a spending limit, a timeout on
every job, and a minimum acceptance rate on the run. When one of them is
breached the run stops, and it says why, because a run that stops without a
reason is a run nobody can learn from.

The limits are checked between records, because a record is the unit of
work: the run cannot stop in the middle of one without throwing away the
work it did.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LimitBreach:
    """One limit that was broken."""

    name: str
    limit: float
    value: float
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        """The breach, as a document."""
        return {
            "name": self.name,
            "limit": self.limit,
            "value": self.value,
            "message": self.message,
        }


@dataclass
class Limits:
    """What a run is allowed to spend, take and produce.

    A limit of zero or less means the limit is not set. The minimum
    acceptance rate is in percent, so a run that has to have half of its
    assets accepted says 50.
    """

    budget_usd: float = 0.0
    timeout_s: float = 0.0
    min_acceptance_rate: float = 0.0
    breaches: list[LimitBreach] = field(default_factory=list)

    def check(
        self,
        cost_usd: float,
        elapsed_s: float,
        accepted: int,
        produced: int,
    ) -> LimitBreach | None:
        """The first limit that is broken, if there is one.

        The spending limit is checked first, because a run that has spent
        too much is the most expensive mistake to let go on.
        """
        if self.budget_usd > 0 and cost_usd > self.budget_usd:
            breach = LimitBreach(
                name="budget_usd",
                limit=self.budget_usd,
                value=round(cost_usd, 4),
                message=f"the run spent ${cost_usd:.4f}, over the ${self.budget_usd:.4f} limit",
            )
            self.breaches.append(breach)
            return breach
        if self.timeout_s > 0 and elapsed_s > self.timeout_s:
            breach = LimitBreach(
                name="timeout_s",
                limit=self.timeout_s,
                value=round(elapsed_s, 1),
                message=f"the run took {elapsed_s:.0f} s, over the {self.timeout_s:.0f} s limit",
            )
            self.breaches.append(breach)
            return breach
        if self.min_acceptance_rate > 0 and produced > 0:
            rate = 100.0 * accepted / produced
            if rate < self.min_acceptance_rate:
                breach = LimitBreach(
                    name="min_acceptance_rate",
                    limit=self.min_acceptance_rate,
                    value=round(rate, 2),
                    message=(
                        f"the judge accepted {rate:.1f}% of the assets, under the "
                        f"{self.min_acceptance_rate:.1f}% limit"
                    ),
                )
                self.breaches.append(breach)
                return breach
        return None

    def stop_reason(self) -> str:
        """Why the run stopped, or an empty string if it did not stop."""
        if not self.breaches:
            return ""
        return self.breaches[0].message
