"""Agents used by the orchestrator."""
import numpy as np

from flint.access import Analyzer, overlap
from flint.features import SuiteFeatures
from flint.masking import CLEANER, POLLUTER, Beliefs, choose_run
from flint.prior import flat_prior


class Agent:
    name = "agent"


class Scout(Agent):
    name = "scout"

    def act(self, case, runner, repeats=2):
        results = []
        for _ in range(repeats):
            if case.price([]) > case.ledger.left:
                case.verdict = "BUDGET_EXHAUSTED"
                return False
            results.append(runner.act(case, [], self.name))
        if None in results:
            case.verdict = "VICTIM_DID_NOT_FINISH"
        elif all(r is False for r in results):
            case.note(self.name, "baseline", result="passes alone")
        elif all(r is True for r in results):
            case.verdict = "FAILS_ALONE"
        else:
            case.verdict = "UNSTABLE_BASELINE"
        return case.verdict is None


class Analyst(Agent):
    name = "analyst"

    def __init__(self, root=None, suite=None):
        self.root, self.suite = root, suite

    def act(self, case):
        if self.suite is None and self.root is not None:
            self.suite = SuiteFeatures(Analyzer(self.root), case.tests, case.seconds)
        if self.suite is None:
            return
        case.features = self.suite.rows(case.victim, range(len(case.tests)))
        victim = self.suite.profiles[case.victim]
        for i in case.open:
            profile = self.suite.profiles[i]
            if profile and victim:
                shared = sorted({w.label() for w in profile.writes for r in victim.reads if overlap(w, r)})
                if shared:
                    case.evidence[i] = shared
        case.note(self.name, "profiled", tests=len(case.tests), with_shared_state=len(case.evidence))


class Forecaster(Agent):
    # doubt: share kept on the flat prior, for state the analyser cannot see
    name = "forecaster"

    def __init__(self, model=None, premise=0.95, doubt=0.3):
        self.model, self.premise, self.doubt = model, premise, doubt

    def act(self, case):
        case.prior, case.prior_source = flat_prior(len(case.tests)), "flat"
        if self.model is not None and case.features is not None:
            learned = self.model.predict(case.features)
            case.prior = (1 - self.doubt) * learned + self.doubt * case.prior
            case.prior_source = "learned"
        case.beliefs = Beliefs(case.prior, premise=self.premise)
        case.note(self.name, "forecast", source=case.prior_source,
                  expected_polluters=round(case.residual(), 3))


class Planner(Agent):
    name = "planner"

    def __init__(self, suspicion=0.8, sweeps=False):
        self.suspicion, self.sweeps = suspicion, sweeps

    def act(self, case):
        ready = sorted(case.open)
        if not ready:
            return None
        chance = case.beliefs.marginals[ready, POLLUTER]
        top = ready[int(np.argmax(chance))]
        if chance.max() >= self.suspicion and case.price([top]) <= case.ledger.left:
            return "group", [top]
        choice = choose_run(case.beliefs, case.seconds, ready, case.overhead,
                            case.victim_seconds, case.ledger.left, self.sweeps)
        return None if choice is None else (choice[0], [int(i) for i in choice[1]])


class Runner(Agent):
    """act() returns True if the victim failed, None if it did not finish."""
    name = "runner"

    def __init__(self, execute):
        self.execute = execute

    def act(self, case, order, charge_to=None):
        self._limit(case)
        failed, seconds = self.execute(list(order))
        case.ledger.charge(charge_to or self.name, seconds)
        return None if failed is None else bool(failed)

    def _limit(self, case):
        if hasattr(self.execute, "deadline"):
            self.execute.deadline = case.ledger.left

    def sweep(self, case, order):
        """Try [t, victim] pairs in turn; one result per pair that was run."""
        self._limit(case)
        results, seconds = self.execute.sweep(list(order))
        case.ledger.charge(self.name, seconds)
        return [None if r is None else bool(r) for r in results]


class Skeptic(Agent):
    name = "skeptic"

    def act(self, case, runner, suspect):
        needed = case.price([suspect]) + case.price([])
        if needed > case.ledger.left:
            case.note(self.name, "unproven", test=case.tests[suspect], reason="budget")
            return None
        again = runner.act(case, [suspect], self.name)
        alone = runner.act(case, [], self.name)
        upheld = again is True and alone is False
        case.note(self.name, "upheld" if upheld else "rejected", test=case.tests[suspect])
        return upheld


class Medic(Agent):
    name = "medic"

    def __init__(self, tries=4):
        self.tries = tries

    def act(self, case, runner):
        for polluter in case.polluters[:1]:
            chance = case.beliefs.marginals[:, CLEANER]
            pool = [i for i in case.open if i not in case.polluters]
            for i in sorted(pool, key=lambda i: -chance[i])[:self.tries]:
                if chance[i] < 0.05 or case.price([polluter, i]) > case.ledger.left:
                    break
                if runner.act(case, [polluter, i], self.name) is False:
                    case.cleaners[polluter] = i
                    case.note(self.name, "cleaner", test=case.tests[i], repairs=case.tests[polluter])
                    break


class Reporter(Agent):
    name = "reporter"

    def act(self, case):
        found = [{
            "test": case.tests[p], "shared_state": case.evidence.get(p, []),
            "cleaned_by": case.tests[case.cleaners[p]] if p in case.cleaners else None,
        } for p in case.polluters]
        return {
            "victim": case.tests[case.victim], "verdict": case.verdict, "polluters": found,
            "victim_did_not_finish_after": [case.tests[i] for i in case.unjudged],
            "expected_polluters_missed": round(case.residual(), 3),
            "fix": case.fix, "prior": case.prior_source, "budget_seconds": case.ledger.budget,
            "spent_seconds": round(case.ledger.spent, 3),
            "spent_by_agent": {k: round(v, 3) for k, v in case.ledger.by_agent.items()},
            "log": case.log,
        }


def _fix_lines(fix):
    if not fix:
        return []
    state = ", ".join(f"`{s}`" for s in fix.get("state", []))
    if fix["status"] == "VERIFIED":
        rest = [f"- Still fails after `{t}`, which needs its own fix" for t in fix["still_failing_after"]]
        rest = [""] + rest if rest else []
        checked = "every test that passed in a full run still does" if fix["suite_checked"] else \
            "a full run does not finish, so the other tests were not compared"
        if fix["kind"] == "narrow":
            return ["", f"Shared between the tests: {state}", "",
                    f"Creating it for every test repairs this ({checked}). See the patch.", *rest]
        return ["", f"Left behind: {state}", "",
                f"This fixture in `{fix['file']}` repairs it ({checked}):", "",
                "```python", fix["fixture"].rstrip(), "```", *rest]
    if state:
        return ["", f"Left behind: {state}. No fix: {fix['reason']}."]
    return ["", f"No fix: {fix['reason']}."]


def as_markdown(report):
    lines = [f"### FLINT: `{report['victim']}`", "",
             f"**{report['verdict'].replace('_', ' ').capitalize()}** after "
             f"{report['spent_seconds']:.1f}s of a {report['budget_seconds']:.0f}s budget.", ""]
    for item in report["polluters"]:
        lines.append(f"- Fails after `{item['test']}`")
        if item["shared_state"]:
            lines.append(f"  - shared state: {', '.join(f'`{s}`' for s in item['shared_state'][:3])}")
        if item["cleaned_by"]:
            lines.append(f"  - `{item['cleaned_by']}` undoes it; its reset belongs in a fixture")
    lines += _fix_lines(report.get("fix"))
    for test in report["victim_did_not_finish_after"][:10]:
        lines.append(f"- The victim hung, crashed or was skipped after `{test}`; check it by hand")
    if report["verdict"] == "STATE_LEFT_ON_DISK":
        lines.append("Another test left files behind that break the victim. Restore the checkout, "
                     "then look for tests that write inside the repository.")
    if report["verdict"] in ("POLLUTER_CONFIRMED", "NO_POLLUTER_FOUND", "INCONCLUSIVE", "BUDGET_EXHAUSTED"):
        lines += ["", f"Expected polluters still unfound: {report['expected_polluters_missed']}"]
    return "\n".join(lines) + "\n"
