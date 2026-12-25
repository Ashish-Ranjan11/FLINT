"""Compare ways of finding polluters under one time budget.

Trees are trained with one state mechanism left out at a time and evaluated on
the mechanism they have not seen. Replays use the measured roles.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from flint.access import Analyzer
from flint.features import SuiteFeatures
from flint.masking import outcome
from flint.network.case import Case, Ledger
from flint.network.orchestrator import build_network
from flint.prior import RolePrior, flat_prior

# name: (seconds to start a run, fixed victim seconds or None for its own)
SCENARIOS = {
    "0.05s start": (0.05, None),
    "1s start": (1.0, None),
    "5s start": (5.0, None),
    "1s start, 20s victim": (1.0, 20.0),
}


class NoCleaners:
    def __init__(self, model):
        self.model = model

    def predict(self, x):
        p = self.model.predict(x).copy()
        p[:, 0] += p[:, 2] - 1e-6
        p[:, 2] = 1e-6
        return p


class World:
    def __init__(self, record, victim, overhead, slow_victim=None):
        self.seconds = np.array(record["seconds"])
        self.v, self.overhead = victim["victim"], overhead
        if slow_victim:
            self.seconds[self.v] = slow_victim
        self.roles = np.zeros(len(self.seconds), int)
        self.roles[victim["polluters"]] = 1
        self.roles[victim["cleaners"]] = 2
        self.spent = 0.0

    def price(self, order):
        return self.overhead + self.seconds[self.v] + self.seconds[list(order)].sum()

    def __call__(self, order):
        cost = self.price(order)
        self.spent += cost
        return bool(outcome(self.roles, order)), cost


class SweepWorld(World):
    def sweep(self, order):
        cost, results = self.overhead, []
        for t in order:
            cost += self.seconds[t] + self.seconds[self.v]
            results.append(self.roles[t] == 1)
            if results[-1]:
                break
        self.spent += cost
        return results, cost


class Trace:
    def __init__(self, world, budget):
        self.world, self.budget, self.found, self.alone = world, budget, [], set()

    def pay(self, cost):
        if self.world.spent + cost > self.budget:
            raise StopIteration
        self.world.spent += cost

    def run(self, order):
        if len(order) == 1:
            self.alone.add(order[0])
        if self.world.spent + self.world.price(order) > self.budget:
            raise StopIteration
        return self.world(order)[0]

    def confirm(self, test):
        self.run([test])
        self.run([])
        self.found.append((self.world.spent, test))


def one_by_one(trace, ranked):
    for t in ranked:
        if trace.run([t]):
            trace.confirm(t)


def splitting(trace, order):
    """Binary splitting; a passing group is taken as clean, as existing tools do."""
    def visit(group):
        if not trace.run(group):
            return
        if len(group) == 1:
            trace.confirm(group[0])
            return
        half = len(group) // 2
        visit(group[half:])
        visit(group[:half])
    visit(list(order))


def splitting_then_singles(trace, order):
    splitting(trace, order)
    found = {t for _, t in trace.found}
    one_by_one(trace, [t for t in order if t not in found and t not in trace.alone])


def pairs_in_one_process(trace, order):
    """Isolated [t, victim] pairs from one process start, until one fails.

    Same price as re-running the victim after every candidate. Carries on with
    the tests after the culprit.
    """
    left = list(order)
    while left:
        hit = next((k for k, t in enumerate(left) if trace.world.roles[t] == 1), None)
        used = left if hit is None else left[:hit + 1]
        trace.pay(trace.world.overhead + float(trace.world.seconds[used].sum())
                  + len(used) * float(trace.world.seconds[trace.world.v]))
        if hit is None:
            return
        trace.confirm(left[hit])
        left = left[hit + 1:]


def ddmin_known_order(trace, order):
    """Single search over a suite order known to fail (an easier problem)."""
    group = list(order)
    while len(group) > 1:
        half = len(group) // 2
        group = group[half:] if trace.run(group[half:]) else group[:half]
    if trace.run(group):
        trace.confirm(group[0])


def failing_order(world, others, rng):
    for _ in range(200):
        order = rng.sample(others, len(others))
        if outcome(world.roles, order):
            return order
    return None


def run_all(record, victim, suite, models, scenario, budget, seed, missed):
    overhead, slow = SCENARIOS[scenario]
    n = len(record["tests"])
    others = [i for i in range(n) if i != victim["victim"]]
    x = suite.rows(victim["victim"], range(n))
    found = {}

    def classic(name, method, order):
        world = World(record, victim, overhead, slow)
        trace = Trace(world, budget)
        try:
            if order is not None:
                method(trace, order)
        except StopIteration:
            pass
        found[name] = trace.found

    rng = random.Random(seed)
    shuffled = rng.sample(others, len(others))
    # same model/flat blend as FLINT
    score = 0.7 * models["xgboost"].predict(x)[:, 1] + 0.3 * flat_prior(1)[0, 1]
    classic("one-by-one", one_by_one, shuffled)
    classic("one-by-one, XGBoost order", one_by_one, sorted(others, key=lambda i: -score[i]))
    times = World(record, victim, overhead, slow)
    value = score / (times.seconds + overhead + times.seconds[times.v])
    pair_value = score / (times.seconds + times.seconds[times.v])
    classic("one-by-one, XGBoost per second", one_by_one, sorted(others, key=lambda i: -value[i]))
    classic("binary splitting", splitting, others)
    classic("splitting, then one-by-one", splitting_then_singles, others)
    classic("one process, suite order", pairs_in_one_process, others)
    classic("one process, XGBoost order", pairs_in_one_process, sorted(others, key=lambda i: -pair_value[i]))
    world = World(record, victim, overhead, slow)
    classic("bisection, failing order given", ddmin_known_order, failing_order(world, others, rng))

    def network(name, model, kind=SweepWorld):
        world = kind(record, victim, overhead, slow)
        case = Case(victim["victim"], record["tests"], world.seconds, Ledger(budget),
                    overhead=overhead, goal="all")
        agents = build_network(world, model=model, suite=suite, premise=False, medic=False)
        times, act = [], agents.skeptic.act

        def watch(case, runner, suspect):
            upheld = act(case, runner, suspect)
            if upheld:
                times.append((case.ledger.spent, suspect))
            return upheld

        agents.skeptic.act = watch
        agents.investigate(case)
        assert case.ledger.spent <= budget + 1e-6
        found[name] = times
        left = sum(world.roles[i] == 1 for i in case.open)
        missed.append((name, scenario, case.residual(), left, case.ledger.left > case.price([0])))

    network("FLINT, flat prior", None)
    network("FLINT, cleaners ignored", NoCleaners(models["xgboost"]))
    network("FLINT, groups only", models["xgboost"], World)
    network("FLINT", models["xgboost"])
    return found


def calibration(p, y, bins=10):
    p, hit = p.ravel(), np.eye(3)[y].ravel()
    index = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(p[index == b].mean() - hit[index == b].mean()) * (index == b).mean()
               for b in range(bins) if (index == b).any())


def bootstrap(values, suites, rng, rounds=2000):
    """95% interval, resampling whole suites because victims share them."""
    grouped = defaultdict(list)
    for v, s in zip(values, suites):
        grouped[s].append(v)
    groups = list(grouped.values())
    sums = np.array([sum(g) for g in groups])
    sizes = np.array([len(g) for g in groups])
    pick = rng.integers(0, len(groups), (rounds, len(groups)))
    return np.percentile(sums[pick].sum(1) / sizes[pick].sum(1), [2.5, 97.5])


def load(folder):
    data = []
    for path in sorted(Path(folder).glob("*/roles.json")):
        record = json.loads(path.read_text())
        suite = SuiteFeatures(Analyzer(path.parent), record["tests"], record["seconds"])
        for victim in record["victims"]:
            n = len(record["tests"])
            keep = [i for i in range(n) if i != victim["victim"]]
            y = np.zeros(n, int)
            y[victim["polluters"]], y[victim["cleaners"]] = 1, 2
            data.append({"name": path.parent.name, "kind": record["kind"], "record": record,
                         "suite": suite, "victim": victim,
                         "x": suite.rows(victim["victim"], keep), "y": y[keep]})
    if not data:
        raise SystemExit(f"No measured suites in {folder}")
    return data


def fit(data):
    x, y = np.vstack([d["x"] for d in data]), np.concatenate([d["y"] for d in data])
    groups = np.concatenate([[d["name"]] * len(d["y"]) for d in data])
    return {m: RolePrior(m).fit(x, y, groups) for m in ("xgboost", "forest", "logistic")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suites", default="out/suites", help="suites used for training")
    parser.add_argument("--test", default=None,
                        help="score on these suites instead of leaving mechanisms out")
    parser.add_argument("--output", default="out/masking_evaluation.json")
    args = parser.parse_args()
    from sklearn.metrics import average_precision_score, log_loss

    data = load(args.suites)
    if args.test and Path(args.test).resolve() == Path(args.suites).resolve():
        parser.error("--test must not be the training folder")
    final = load(args.test) if args.test else None
    scored = final or data
    kinds = sorted({d["kind"] for d in scored})
    print(f"{len(scored)} victims, {len({d['name'] for d in scored})} suites, {len(kinds)} mechanisms")

    scores, rows, missed = defaultdict(list), [], []
    models = fit(data) if final else None
    for kind in kinds:
        if not final:
            models = fit([d for d in data if d["kind"] != kind])
        test = [d for d in scored if d["kind"] == kind]
        tx, ty = np.vstack([d["x"] for d in test]), np.concatenate([d["y"] for d in test])
        for name, model in models.items():
            p = model.predict(tx)
            scores[name].append({
                "held_out": kind, "ap_polluter": average_precision_score(ty == 1, p[:, 1]),
                "ap_cleaner": average_precision_score(ty == 2, p[:, 2]),
                "log_loss": log_loss(ty, p, labels=[0, 1, 2]), "ece": calibration(p, ty)})
        for k, d in enumerate(test):
            for scenario, (overhead, slow) in SCENARIOS.items():
                world = World(d["record"], d["victim"], overhead, slow)
                exhaustive = sum(world.price([i]) for i in range(len(world.seconds)) if i != world.v)
                found = run_all(d["record"], d["victim"], d["suite"], models, scenario,
                                exhaustive, f"{d['name']}:{k}", missed)
                truth = set(d["victim"]["polluters"])
                for method, times in found.items():
                    assert {t for _, t in times} <= truth
                    rows.append({
                        "id": f"{d['name']}:{k}", "suite": d["name"], "kind": kind, "scenario": scenario, "method": method,
                        "masked": bool(d["victim"]["cleaners"]),
                        "first": times[0][0] / exhaustive if times else 1.0,
                        "hit": bool(times),
                        **{f"recall@{int(b * 100)}": sum(t <= b * exhaustive for t, _ in times) / len(truth)
                           for b in (0.1, 0.25, 0.5, 1.0)}})
        print(kind, "done", flush=True)

    print("\nRole model (mean over mechanisms)")
    for name, folds in scores.items():
        print(f"  {name:9}" + "".join(
            f" {m}={np.mean([f[m] for f in folds]):.3f}" for m in ("ap_polluter", "ap_cleaner", "log_loss", "ece")))
    print("  XGBoost per mechanism:", {f["held_out"]: round(f["ap_polluter"], 2) for f in scores["xgboost"]})

    rng, table = np.random.default_rng(0), []
    columns = ("first", "hit", "recall@10", "recall@25", "recall@50", "recall@100")
    for scenario in SCENARIOS:
        print(f"\n{scenario}. 'first' = share of exhaustive time to a confirmed polluter")
        print(f"  {'method':32}" + "".join(f"{c:>12}" for c in columns))
        for method in dict.fromkeys(r["method"] for r in rows):
            part = [r for r in rows if r["method"] == method and r["scenario"] == scenario]
            entry = {"scenario": scenario, "method": method, "victims": len(part)}
            for c in columns:
                values = [float(r[c]) for r in part]
                entry[c] = float(np.mean(values))
                entry[c + "_ci"] = [float(v) for v in bootstrap(values, [r["suite"] for r in part], rng)]
            table.append(entry)
            print(f"  {method:32}" + "".join(f"{entry[c]:>12.3f}" for c in columns)
                  + f"   first CI [{entry['first_ci'][0]:.3f}, {entry['first_ci'][1]:.3f}]")
    print("\nPaired difference in 'first', FLINT minus rival (negative: FLINT is faster)")
    for scenario in SCENARIOS:
        ours = {r["id"]: r for r in rows if r["method"] == "FLINT" and r["scenario"] == scenario}
        for method in dict.fromkeys(r["method"] for r in rows if r["method"] != "FLINT"):
            pairs = [(ours[r["id"]]["first"] - r["first"], r["suite"]) for r in rows
                     if r["method"] == method and r["scenario"] == scenario]
            low, high = bootstrap([p[0] for p in pairs], [p[1] for p in pairs], rng)
            print(f"  {scenario:21} {method:32} {np.mean([p[0] for p in pairs]):+.3f}  [{low:+.3f}, {high:+.3f}]")

    print("\n'first' per mechanism at 1s start-up")
    for method in ("one-by-one, XGBoost per second", "one process, suite order", "one process, XGBoost order", "FLINT, flat prior", "FLINT"):
        print(f"  {method:32}" + "".join(
            f" {kind}={np.mean([r['first'] for r in rows if r['method'] == method and r['kind'] == kind and r['scenario'] == '1s start']):.3f}"
            for kind in kinds))

    print("\nPolluters missed when the network stopped by choice: predicted vs actual, per victim")
    for method in dict.fromkeys(m[0] for m in missed):
        part = [m for m in missed if m[0] == method and m[4]]
        if part:
            print(f"  {method:32} predicted {np.mean([m[2] for m in part]):.3f}"
                  f"  actual {np.mean([m[3] for m in part]):.3f}  ({len(part)} runs)")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"models": scores, "planning": table, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
