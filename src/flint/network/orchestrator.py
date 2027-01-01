"""Search loop over the agents."""
from flint.masking import POLLUTER
from flint.network.agents import (
    Analyst, Forecaster, Medic, Planner, Reporter, Runner, Scout, Skeptic,
)


class Orchestrator:
    def __init__(self, scout, analyst, forecaster, planner, runner, skeptic, medic, reporter,
                 residual=0.05, max_errors=3, fixer=None):
        self.scout, self.analyst, self.forecaster, self.planner = scout, analyst, forecaster, planner
        self.runner, self.skeptic, self.medic, self.reporter = runner, skeptic, medic, reporter
        self.residual, self.max_errors, self.fixer = residual, max_errors, fixer

    def investigate(self, case):
        case.open = set(range(len(case.tests))) - {case.victim}
        if self.scout is None or self.scout.act(case, self.runner):
            self.analyst.act(case)
            self.forecaster.act(case)
            self._search(case)
            if self.medic is not None and case.polluters:
                self.medic.act(case, self.runner)
            if self.fixer is not None and case.polluters:
                self.fixer.act(case)
        return self.reporter.act(case)

    def _search(self, case):
        errors, rejected = 0, {}
        while case.residual() > self.residual:
            choice = self.planner.act(case)
            if choice is None:
                break
            kind, order = choice
            if kind == "sweep":
                results = self.runner.sweep(case, order)
                broken = [t for t, r in zip(order, results) if r is None]
                case.open.difference_update(broken)
                case.unjudged += broken
                failing = [t for t, r in zip(order, results) if r]
                cleared = [t for t, r in zip(order, results) if r is False]
                case.beliefs.observe_sweep(cleared, failing[0] if failing else None)
                case.note("runner", "sweep", planned=len(order), run=len(results), errors=len(broken),
                          victim="FAIL" if failing else "PASS", residual=round(case.residual(), 3))
                errors += not results or len(broken) == len(results)
                if errors >= self.max_errors:
                    case.verdict = "RUNS_KEEP_ERRORING"
                    return
                order, failed = failing[:1], bool(failing)
            else:
                failed = self.runner.act(case, order)
                if failed is None:
                    errors += 1
                    case.note("runner", "error", tests=len(order))
                    if len(order) == 1:
                        case.open.discard(order[0])
                        case.unjudged.append(order[0])
                    if errors >= self.max_errors:
                        case.verdict = "RUNS_KEEP_ERRORING"
                        return
                    continue
                case.beliefs.observe(order, failed)
                case.note("runner", "run", tests=len(order), victim="FAIL" if failed else "PASS",
                          residual=round(case.residual(), 3))
            if len(order) == 1 and failed:
                suspect = order[0]
                upheld = self.skeptic.act(case, self.runner, suspect)
                if upheld:
                    case.polluters.append(suspect)
                    case.open.discard(suspect)
                    case.beliefs.settle(suspect, POLLUTER)
                    if case.goal == "first":
                        break
                elif upheld is None:
                    break
                else:
                    case.beliefs.observe([suspect], False)
                    rejected[suspect] = rejected.get(suspect, 0) + 1
                    if rejected[suspect] >= 2:
                        case.verdict = "UNSTABLE_RESULTS"
                        return
        if case.polluters:
            case.verdict = "POLLUTER_CONFIRMED"
        elif case.unjudged:
            case.verdict = "INCONCLUSIVE"
        elif case.residual() <= self.residual:
            case.verdict = "NO_POLLUTER_FOUND"
        else:
            case.verdict = "BUDGET_EXHAUSTED"


def build_network(execute, model=None, root=None, suite=None, premise=True, medic=True, **options):
    return Orchestrator(
        Scout() if premise else None, Analyst(root, suite), Forecaster(model),
        Planner(sweeps=hasattr(execute, "sweep")),
        Runner(execute), Skeptic(), Medic() if medic else None, Reporter(), **options)
