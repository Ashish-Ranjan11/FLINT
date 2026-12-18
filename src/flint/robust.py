"""Open-set Bayesian experimental planning with a latent outcome-noise rate."""
import argparse
import itertools
import json
import math
from pathlib import Path

from flint.agent import EXPERIMENTS, cost, execute_pytest


KNOWN = {
    "stable": (0, 0, 0, 0),
    "order": (0, 0, 1, 1),
    "environment": (0, 1, 0, 1),
    "interaction": (0, 0, 0, 1),
    "persistent": (1, 1, 1, 1),
}
UNKNOWN = tuple(
    pattern
    for pattern in itertools.product((0, 1), repeat=4)
    if pattern not in KNOWN.values()
)
NOISE_RATES = (0.02, 0.15, 0.30)
OUT_OF_MODEL = "out_of_model"


def initial_posterior():
    # Each of the six classes has equal prior mass. Unknown patterns
    # share one class's mass, rather than receiving 11 times the prior.
    posterior = {}
    patterns_by_class = {label: (pattern,) for label, pattern in KNOWN.items()}
    patterns_by_class[OUT_OF_MODEL] = UNKNOWN
    for label, patterns in patterns_by_class.items():
        for pattern in patterns:
            for noise in NOISE_RATES:
                posterior[(label, pattern, noise)] = (
                    1 / (6 * len(patterns) * len(NOISE_RATES))
                )
    return posterior


def class_posterior(posterior):
    result = {label: 0.0 for label in (*KNOWN, OUT_OF_MODEL)}
    for (label, _, _), mass in posterior.items():
        result[label] += mass
    return result


def noise_posterior(posterior):
    result = {noise: 0.0 for noise in NOISE_RATES}
    for (_, _, noise), mass in posterior.items():
        result[noise] += mass
    return result


def failure_probability(model, experiment):
    _, pattern, noise = model
    bit = pattern[EXPERIMENTS.index(experiment)]
    return 1 - noise if bit else noise


def posterior_update(posterior, experiment, failed):
    weights = {}
    for model, mass in posterior.items():
        p = failure_probability(model, experiment)
        weights[model] = mass * (p if failed else 1 - p)
    normalizer = sum(weights.values())
    return {model: mass / normalizer for model, mass in weights.items()}


def entropy(probabilities):
    return -sum(p * math.log2(p) for p in probabilities if p > 0)


def class_information_gain(posterior, experiment):
    p_fail = sum(
        mass * failure_probability(model, experiment)
        for model, mass in posterior.items()
    )
    before = entropy(class_posterior(posterior).values())
    after = (
        p_fail * entropy(
            class_posterior(posterior_update(posterior, experiment, True)).values()
        )
        + (1 - p_fail) * entropy(
            class_posterior(posterior_update(posterior, experiment, False)).values()
        )
    )
    return max(0.0, before - after)


def investigate_robust(
    execute, budget=16, threshold=0.9, require_coverage=True
):
    if budget < 1:
        raise ValueError("Budget must be positive")
    if not 0.5 < threshold < 1:
        raise ValueError("Threshold must be between 0.5 and 1")
    posterior = initial_posterior()
    history = []
    observed = set()
    spent = 0
    while spent < budget:
        available = [e for e in EXPERIMENTS if cost(e) <= budget - spent]
        if not available:
            break
        # Coverage is a deliberate safety/efficiency trade-off.
        unseen = [e for e in available if e not in observed]
        candidates = unseen if require_coverage and unseen else available
        experiment = max(
            candidates,
            key=lambda e: class_information_gain(posterior, e) / cost(e),
        )
        score = class_information_gain(posterior, experiment) / cost(experiment)
        result = execute(experiment)
        spent += cost(experiment)
        if result["status"] in {"PASS", "FAIL"}:
            posterior = posterior_update(
                posterior, experiment, result["status"] == "FAIL"
            )
            observed.add(experiment)
        beliefs = class_posterior(posterior)
        history.append({
            "experiment": list(experiment),
            "information_gain_per_cost": score,
            "cost": cost(experiment),
            "result": result,
            "posterior": beliefs,
            "noise_posterior": noise_posterior(posterior),
        })
        leader = max(beliefs, key=beliefs.get)
        coverage_ok = len(observed) >= (4 if require_coverage else 2)
        if coverage_ok and beliefs[leader] >= threshold:
            break

    beliefs = class_posterior(posterior)
    leader = max(beliefs, key=beliefs.get)
    coverage_ok = len(observed) >= (4 if require_coverage else 2)
    supported = coverage_ok and beliefs[leader] >= threshold

    return {
        "policy": "robust" if require_coverage else "robust_no_coverage",
        "budget": budget,
        "spent": spent,
        "diagnosis": leader if supported and leader in KNOWN else "INCONCLUSIVE",
        "reason": (
            "STRUCTURED_HYPOTHESIS_SUPPORTED"
            if supported and leader in KNOWN
            else "OUT_OF_MODEL_SUPPORTED"
            if supported and leader == OUT_OF_MODEL
            else "INSUFFICIENT_EVIDENCE"
        ),
        "contexts_observed": len(observed),
        "posterior": beliefs,
        "noise_posterior": noise_posterior(posterior),
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=tuple(KNOWN), default="interaction")
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--no-coverage", action="store_true")
    parser.add_argument("--output", default="out/robust.json")
    args = parser.parse_args()

    report = investigate_robust(
        lambda experiment: execute_pytest(args.case, experiment),
        budget=args.budget,
        require_coverage=not args.no_coverage,
    )
    report["benchmark_case"] = args.case
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    print(f"Diagnosis: {report['diagnosis']} ({report['reason']})")
    print(f"Units: {report['spent']}/{report['budget']}")
    print(f"Contexts: {report['contexts_observed']}/4")
    print("Class posterior:", report["posterior"])
    print("Noise posterior:", report["noise_posterior"])
    print("Report:", path)


if __name__ == "__main__":
    main()
