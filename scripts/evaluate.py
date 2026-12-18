import argparse
import csv
import json
import random

from collections import defaultdict
from pathlib import Path
from statistics import mean

from flint.agent import investigate


KNOWN = (
    "stable",
    "order",
    "environment",
    "interaction",
    "persistent",
)

UNKNOWN = (
    "either_condition",
    "exclusive_condition",
)

POLICIES = ("random", "fixed", "adaptive")

PROFILES = {
    "clean": (0.00, 0.00),
    "noisy": (0.15, 0.00),
    "severe": (0.30, 0.05),
}

BUDGETS = (4, 8, 12, 16)


def world(case, experiment):
    before, strict = experiment

    return {
        "stable": False,
        "order": before,
        "environment": strict,
        "interaction": before and strict,
        "persistent": True,
        "either_condition": before or strict,
        "exclusive_condition": before != strict,
    }[case]


def make_executor(case, profile, seed):

    noise, error_rate = PROFILES[profile]
    counts = defaultdict(int)

    def execute(experiment):

        counts[experiment] += 1

        rng = random.Random(
            f"{seed}:{case}:{experiment}:{counts[experiment]}"
        )

        if rng.random() < error_rate:
            return {"status": "ERROR"}

        failed = world(case, experiment)

        if rng.random() < noise:
            failed = not failed

        return {
            "status": "FAIL" if failed else "PASS"
        }

    return execute


def run_evaluation(seeds):

    records = []

    for profile in PROFILES:

        for budget in BUDGETS:

            for case in KNOWN + UNKNOWN:

                for seed in range(seeds):

                    for policy in POLICIES:

                        executor = make_executor(
                            case, profile, seed
                        )

                        report = investigate(
                            executor,
                            budget=budget,
                            policy=policy,
                            seed=seed,
                        )

                        diagnosis = report["diagnosis"]
                        known = case in KNOWN

                        records.append({
                            "profile": profile,
                            "budget": budget,
                            "case": case,
                            "known": known,
                            "seed": seed,
                            "policy": policy,
                            "diagnosis": diagnosis,
                            "correct": known and diagnosis == case,
                            "abstained": diagnosis == "INCONCLUSIVE",
                            "wrong": (
                                diagnosis != "INCONCLUSIVE"
                                and diagnosis != case
                            ),
                            "units": report["spent"],
                            "experiments": len(report["history"]),
                            "confidence": max(
                                report["posterior"].values()
                            ),
                        })

    return records


def summarize(records):

    groups = defaultdict(list)

    for row in records:

        groups[(
            row["profile"],
            row["budget"],
            row["policy"],
            row["known"],
        )].append(row)

    summary = []

    for key, rows in groups.items():

        profile, budget, policy, known = key

        summary.append({
            "profile": profile,
            "budget": budget,
            "policy": policy,
            "known": known,
            "investigations": len(rows),
            "accuracy": (
                round(mean(r["correct"] for r in rows), 4)
                if known else None
            ),
            "wrong_rate": round(
                mean(r["wrong"] for r in rows), 4
            ),
            "abstention_rate": round(
                mean(r["abstained"] for r in rows), 4
            ),
            "mean_units": round(
                mean(r["units"] for r in rows), 3
            ),
            "mean_experiments": round(
                mean(r["experiments"] for r in rows), 3
            ),
        })

    return summary


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=100)
    args = parser.parse_args()

    if args.seeds < 1:
        parser.error("--seeds must be positive")

    print("FLINT | Comparative Policy Evaluation")

    records = run_evaluation(args.seeds)
    summary = summarize(records)

    out = Path("out")
    out.mkdir(exist_ok=True)

    with (out / "evaluation.csv").open("w") as file:

        writer = csv.DictWriter(
            file, fieldnames=list(records[0])
        )

        writer.writeheader()
        writer.writerows(records)

    (out / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print(f"\nInvestigations: {len(records)}")

    for profile in PROFILES:

        print(f"\nPROFILE: {profile.upper()}")
        print("-" * 75)

        print(
            f"{'Budget':<8}"
            f"{'Policy':<12}"
            f"{'Accuracy':<12}"
            f"{'Wrong':<12}"
            f"{'Abstain':<12}"
            f"{'Mean units':<12}"
        )

        for row in summary:

            if row["profile"] != profile or not row["known"]:
                continue

            print(
                f'{row["budget"]:<8}'
                f'{row["policy"]:<12}'
                f'{row["accuracy"]:<12.1%}'
                f'{row["wrong_rate"]:<12.1%}'
                f'{row["abstention_rate"]:<12.1%}'
                f'{row["mean_units"]:<12.3f}'
            )

    print("\nUNKNOWN FAILURE EVALUATION (budget=16)")

    for row in summary:

        if row["known"] or row["budget"] != 16:
            continue

        print(
            f'{row["profile"]:<10}'
            f'{row["policy"]:<12}'
            f'False diagnosis: {row["wrong_rate"]:.1%}  '
            f'Abstention: {row["abstention_rate"]:.1%}'
        )

    print("\nReports:")
    print("out/evaluation.csv")
    print("out/evaluation_summary.json")


if __name__ == "__main__":
    main()
