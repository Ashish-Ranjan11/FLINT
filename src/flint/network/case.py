"""State shared by the agents during one investigation."""
from dataclasses import dataclass, field

import numpy as np


class Ledger:
    def __init__(self, budget):
        self.budget, self.spent, self.by_agent = float(budget), 0.0, {}

    @property
    def left(self):
        return self.budget - self.spent

    def charge(self, agent, seconds):
        self.spent += seconds
        self.by_agent[agent] = self.by_agent.get(agent, 0.0) + seconds


@dataclass
class Case:
    victim: int
    tests: list
    seconds: np.ndarray
    ledger: Ledger
    overhead: float = 1.0
    goal: str = "first"  # or "all"
    features: object = None
    evidence: dict = field(default_factory=dict)
    prior: np.ndarray = None
    prior_source: str = "flat"
    beliefs: object = None
    open: set = field(default_factory=set)
    polluters: list = field(default_factory=list)
    cleaners: dict = field(default_factory=dict)
    unjudged: list = field(default_factory=list)  # victim did not finish
    fix: dict = None
    verdict: str = None
    log: list = field(default_factory=list)

    @property
    def victim_seconds(self):
        return float(self.seconds[self.victim])

    def price(self, order):
        return self.overhead + self.victim_seconds + float(sum(self.seconds[i] for i in order))

    def residual(self):
        """Expected number of polluters among tests not yet settled."""
        if self.beliefs is None or not self.open:
            return 0.0
        return float(self.beliefs.marginals[sorted(self.open), 1].sum())

    def note(self, agent, event, **detail):
        self.log.append({"step": len(self.log) + 1, "agent": agent, "event": event,
                         "spent": round(self.ledger.spent, 3), **detail})
