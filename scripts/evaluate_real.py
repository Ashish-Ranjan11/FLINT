"""Score the searches on order-dependent tests measured by collect_roles.py.

The main result uses the prior shipped with the package, trained on generated
suites only. With --retrain, a second one is fitted on the other projects as well.
Every mean is taken per project first.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from evaluate_masking import SCENARIOS, World, fit, load, run_all

from flint.access import Analyzer
from flint.features import SuiteFeatures
from flint.masking import outcome
from flint.network.live import load_model


def load_real(roles, sources):
    data, issues, agree = [], Counter(), Counter()
    projects = Counter()
    for path in sorted(Path(roles).glob("*.json")):
        raw = json.loads(path.read_text())
        projects["listed"] += 1
        if raw.get("error"):
            projects["could not collect"] += 1
            continue
        if not raw.get("victims"):
            projects["no listed victim passes here"] += 1
            continue
        index = {t: i for i, t in enumerate(raw["tests"])}
        usable = [v for v in raw["victims"] if not v["issue"]]
        issues.update(v["issue"] or "usable" for v in raw["victims"])
        projects["usable" if usable else "no usable victim"] += 1
        if not usable:
            continue
        suite = SuiteFeatures(Analyzer(Path(sources) / raw["project"] / "repo"),
                              raw["tests"], raw["seconds"])
        for v in usable:
            polluters = {index[t] for t in v["polluters"]}
            cleaners = {index[t] for ts in v["cleaners"].values() for t in ts} - polluters
            victim = {"victim": index[v["victim"]], "polluters": sorted(polluters),
                      "cleaners": sorted(cleaners)}
            roles_now = np.zeros(len(index), int)
            roles_now[victim["polluters"]], roles_now[victim["cleaners"]] = 1, 2
            for g in v["groups"]:
                if g["status"] in ("PASS", "FAIL"):
                    agree["runs"] += 1
                    agree["match"] += int(bool(outcome(roles_now, g["order"])) == (g["status"] == "FAIL"))
            keep = [i for i in range(len(index)) if i != victim["victim"]]
            data.append({"name": raw["project"], "kind": raw["project"], "victim": victim,
                         "record": {"tests": raw["tests"], "seconds": raw["seconds"]},
                         "suite": suite, "x": suite.rows(victim["victim"], keep),
                         "y": roles_now[keep]})
    return data, projects, issues, agree


def per_project(rows, key):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["project"]].append(float(r[key]))
    return np.array([np.mean(v) for _, v in sorted(grouped.items())])


def interval(values, rng, rounds=4000):
    pick = rng.integers(0, len(values), (rounds, len(values)))
    return np.percentile(values[pick].mean(1), [2.5, 97.5])


def score(data, models_for, label, rng):
    rows, missed = [], []
    for k, d in enumerate(data):
        for scenario, (overhead, slow) in SCENARIOS.items():
            world = World(d["record"], d["victim"], overhead, slow)
            budget = sum(world.price([i]) for i in range(len(world.seconds)) if i != world.v)
            found = run_all(d["record"], d["victim"], d["suite"], models_for(d["name"]),
                            scenario, budget, f"{d['name']}:{k}", missed)
            for method, times in found.items():
                assert {t for _, t in times} <= set(d["victim"]["polluters"])
                rows.append({"project": d["name"], "case": k, "scenario": scenario, "method": method,
                             "first": times[0][0] / budget if times else 1.0, "hit": bool(times)})
    print(f"\n{label}: share of one-by-one time to the first confirmed polluter")
    for scenario in SCENARIOS:
        print(f"  {scenario}")
        ours = per_project([r for r in rows if r["scenario"] == scenario and r["method"] == "FLINT"], "first")
        for method in dict.fromkeys(r["method"] for r in rows):
            part = [r for r in rows if r["scenario"] == scenario and r["method"] == method]
            first = per_project(part, "first")
            low, high = interval(first, rng)
            a, b = interval(ours - first, rng)
            print(f"    {method:32} {first.mean():.3f} [{low:.3f}, {high:.3f}]"
                  f"  found {per_project(part, 'hit').mean():.3f}"
                  f"  FLINT minus this {np.mean(ours - first):+.3f} [{a:+.3f}, {b:+.3f}]")
    ending = [m for m in missed if m[0] == "FLINT" and m[4]]
    print(f"  polluters left when FLINT stopped: predicted {np.mean([m[2] for m in ending]):.2f}, "
          f"actual {np.mean([m[3] for m in ending]):.2f}")
    return rows


def ranking(data, model_for):
    from sklearn.metrics import average_precision_score
    precision, chance, top = defaultdict(list), defaultdict(list), defaultdict(list)
    for d in data:
        p, y = model_for(d["name"]).predict(d["x"])[:, 1], d["y"] == 1
        precision[d["name"]].append(average_precision_score(y, p))
        chance[d["name"]].append(y.mean())
        top[d["name"]].append(y[np.argsort(-p, kind="stable")[:10]].any())
    return [np.mean([np.mean(v) for v in t.values()]) for t in (precision, chance, top)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roles", required=True)
    parser.add_argument("--sources", required=True, help="the collector's --work folder")
    parser.add_argument("--retrain", default=None, help="generated suites to train with")
    parser.add_argument("--output", default="out/real_evaluation.json")
    args = parser.parse_args()
    data, projects, issues, agree = load_real(args.roles, args.sources)
    print("Projects:", dict(projects))
    print("Victims:", dict(issues))
    if not data:
        raise SystemExit("Nothing usable yet")
    print(f"Role model matches {agree['match']}/{agree['runs']} longer runs")
    print(f"Victims with a cleaner: {sum(bool(d['victim']['cleaners']) for d in data)}/{len(data)}")
    print(f"Median polluters {np.median([len(d['victim']['polluters']) for d in data]):.0f}, "
          f"candidates {np.median([len(d['y']) for d in data]):.0f}")
    names = sorted({d["name"] for d in data})
    rng = np.random.default_rng(0)
    shipped = load_model()
    print("Shipped prior: average precision %.3f, chance %.3f, polluter in top 10 %.3f"
          % tuple(ranking(data, lambda _: shipped)))
    results = {"projects": projects, "victims": issues, "agreement": agree,
               "shipped": score(data, lambda _: {"xgboost": shipped}, "Shipped prior", rng)}
    if args.retrain:
        generated = load(args.retrain)
        folds = {}
        for f, held in enumerate(np.array_split(np.random.default_rng(1).permutation(names), min(8, len(names)))):
            models = fit(generated + [d for d in data if d["name"] not in held])
            folds.update({n: models for n in held})
        for kind in ("xgboost", "forest", "logistic"):
            print(f"Retrained {kind}: average precision %.3f, chance %.3f, polluter in top 10 %.3f"
                  % tuple(ranking(data, lambda n: folds[n][kind])))
        results["retrained"] = score(data, lambda n: folds[n], "Retrained on other projects", rng)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
