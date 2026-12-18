"""Matched-policy robustness evaluation using the Stage 3 simulator."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from evaluate import KNOWN, UNKNOWN, PROFILES, make_executor
from flint.agent import investigate
from flint.robust import investigate_robust


POLICIES = ("adaptive", "robust", "robust_no_coverage")
BUDGETS = (4, 8, 12, 16, 24)


def evaluate(seeds):
    rows = []
    for profile in PROFILES:
        for budget in BUDGETS:
            for case in KNOWN + UNKNOWN:
                known = case in KNOWN
                for seed in range(seeds):
                    for policy in POLICIES:
                        execute = make_executor(case, profile, seed)
                        if policy == "adaptive":
                            report = investigate(execute, budget=budget, seed=seed)
                        else:
                            report = investigate_robust(
                                execute,
                                budget=budget,
                                require_coverage=policy == "robust",
                            )
                        diagnosis = report["diagnosis"]
                        abstained = diagnosis == "INCONCLUSIVE"
                        rows.append({
                            "profile": profile,
                            "budget": budget,
                            "case": case,
                            "known": known,
                            "seed": seed,
                            "policy": policy,
                            "diagnosis": diagnosis,
                            "correct": known and diagnosis == case,
                            "abstained": abstained,
                            "false_diagnosis": not abstained and diagnosis != case,
                            "out_of_model_supported": (
                                report.get("reason") == "OUT_OF_MODEL_SUPPORTED"
                            ),
                            "units": report["spent"],
                            "experiments": len(report["history"]),
                        })
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["profile"], row["budget"], row["policy"], row["known"])].append(row)
    results = []
    for (profile, budget, policy, known), group in groups.items():
        acted = [r for r in group if not r["abstained"]]
        results.append({
            "profile": profile,
            "budget": budget,
            "policy": policy,
            "known": known,
            "investigations": len(group),
            "accuracy": mean(r["correct"] for r in group) if known else None,
            "selective_accuracy": (
                mean(r["correct"] for r in acted) if known and acted else None
            ),
            "false_diagnosis_rate": mean(r["false_diagnosis"] for r in group),
            "abstention_rate": mean(r["abstained"] for r in group),
            "out_of_model_support_rate": mean(r["out_of_model_supported"] for r in group),
            "mean_units": mean(r["units"] for r in group),
        })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    rows = evaluate(args.seeds)
    results = summarize(rows)
    out = Path("out")
    out.mkdir(exist_ok=True)
    with (out / "robust_evaluation.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "robust_evaluation_summary.json").write_text(json.dumps(results, indent=2))
    print(f"Investigations: {len(rows)}")
    for budget in (8, 16, 24):
        for profile in PROFILES:
            print(f"\nBudget={budget} | profile={profile}")
            print(f"{'Policy':<22} {'Accuracy':>10} {'Wrong':>9} {'Abstain':>9} {'Units':>8} {'OOD false':>10}")
            for row in results:
                if not row["known"] or row["budget"] != budget or row["profile"] != profile:
                    continue
                unknown = next(
                    r for r in results
                    if not r["known"] and r["budget"] == budget
                    and r["profile"] == profile and r["policy"] == row["policy"]
                )
                print(
                    f'{row["policy"]:<22} {row["accuracy"]:>10.1%} '
                    f'{row["false_diagnosis_rate"]:>9.1%} '
                    f'{row["abstention_rate"]:>9.1%} '
                    f'{row["mean_units"]:>8.2f} {unknown["false_diagnosis_rate"]:>10.1%}'
                )
    print("\nSaved out/robust_evaluation.csv and out/robust_evaluation_summary.json")


if __name__ == "__main__":
    main()
