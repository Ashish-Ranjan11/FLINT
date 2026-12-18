import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from pathlib import Path
from time import perf_counter


HYPOTHESES = (
    "stable",
    "order",
    "environment",
    "interaction",
    "persistent",
    "unmodelled",
)

EXPERIMENTS = (
    (False, False),
    (False, True),
    (True, False),
    (True, True),
)


def likelihood(hypothesis, experiment):
    before, strict = experiment

    if hypothesis == "unmodelled":
        return 0.5

    fails = {
        "stable": False,
        "order": before,
        "environment": strict,
        "interaction": before and strict,
        "persistent": True,
    }[hypothesis]

    return 0.98 if fails else 0.02


def entropy(beliefs):
    return -sum(
        p * math.log2(p)
        for p in beliefs.values()
        if p > 0
    )


def update(beliefs, experiment, failed):
    weights = {
        h: p * (
            likelihood(h, experiment)
            if failed
            else 1 - likelihood(h, experiment)
        )
        for h, p in beliefs.items()
    }

    total = sum(weights.values())

    return {
        h: w / total
        for h, w in weights.items()
    }


def cost(experiment):
    return 2 if experiment[0] else 1


def information_gain(beliefs, experiment):
    p_fail = sum(
        p * likelihood(h, experiment)
        for h, p in beliefs.items()
    )

    expected_entropy = (
        p_fail
        * entropy(update(beliefs, experiment, True))
        + (1 - p_fail)
        * entropy(update(beliefs, experiment, False))
    )

    return entropy(beliefs) - expected_entropy


def investigate(
    execute,
    budget=16,
    policy="adaptive",
    seed=42,
    threshold=0.9,
):
    if budget < 1 or policy not in {"adaptive", "random", "fixed"}:
        raise ValueError("Invalid budget or policy")

    beliefs = {
        h: 1 / len(HYPOTHESES)
        for h in HYPOTHESES
    }

    rng = random.Random(seed)
    history = []
    spent = 0
    observed_contexts = set()

    while spent < budget:
        available = [
            e for e in EXPERIMENTS
            if cost(e) <= budget - spent
        ]

        if not available:
            break

        if policy == "adaptive":
            experiment = max(
                available,
                key=lambda e:
                    information_gain(beliefs, e) / cost(e),
            )
        elif policy == "fixed":
            experiment = next(
                EXPERIMENTS[(len(history) + offset) % len(EXPERIMENTS)]
                for offset in range(len(EXPERIMENTS))
                if EXPERIMENTS[
                    (len(history) + offset) % len(EXPERIMENTS)
                ] in available
            )
        else:
            experiment = rng.choice(available)

        score = (
            information_gain(beliefs, experiment)
            / cost(experiment)
        )

        result = execute(experiment)
        spent += cost(experiment)

        if result["status"] in {"PASS", "FAIL"}:
            beliefs = update(
                beliefs,
                experiment,
                result["status"] == "FAIL",
            )
            observed_contexts.add(experiment)

        history.append({
            "experiment": {
                "polluter_first": experiment[0],
                "strict": experiment[1],
            },
            "information_gain_per_cost": score,
            "cost": cost(experiment),
            "result": result,
            "posterior": beliefs.copy(),
        })

        leader = max(beliefs, key=beliefs.get)

        if (
            leader != "unmodelled"
            and beliefs[leader] >= threshold
            and len(observed_contexts) >= 2
        ):
            break

    leader = max(beliefs, key=beliefs.get)

    supported = (
        leader != "unmodelled"
        and beliefs[leader] >= threshold
        and len(observed_contexts) >= 2
    )

    return {
        "policy": policy,
        "budget": budget,
        "spent": spent,
        "diagnosis": leader if supported else "INCONCLUSIVE",
        "posterior": beliefs,
        "history": history,
    }


def execute_pytest(case, experiment):
    before, strict = experiment

    prefix = "benchmarks/test_agent_cases.py::"

    nodes = (
        [prefix + "test_polluter"] if before else []
    ) + [prefix + "test_victim"]

    env = os.environ.copy()

    env.update(
        FLINT_BENCH_CASE=case,
        FLINT_STRICT=str(int(strict)),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )

    env.pop("PYTEST_ADDOPTS", None)

    start = perf_counter()
    status = "ERROR"
    output = ""

    with tempfile.TemporaryDirectory() as tmp:

        xml = Path(tmp) / "report.xml"

        command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--color=no",
            "-p",
            "no:cacheprovider",
            f"--junitxml={xml}",
            *nodes,
        ]

        try:
            result = subprocess.run(
                command,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )

            output = result.stdout + result.stderr

            if result.returncode in (0, 1) and xml.exists():

                matches = [
                    t for t in ET.parse(xml).iter("testcase")
                    if t.get("name") == "test_victim"
                ]

                if len(matches) == 1:
                    test = matches[0]

                    if (
                        test.find("error") is None
                        and test.find("skipped") is None
                    ):
                        status = (
                            "FAIL"
                            if test.find("failure") is not None
                            else "PASS"
                        )

        except subprocess.TimeoutExpired:
            status = "TIMEOUT"

        except ET.ParseError:
            status = "ERROR"

    return {
        "status": status,
        "seconds": round(perf_counter() - start, 3),
        "output": output,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--case",
        choices=HYPOTHESES[:-1],
        default="interaction",
    )

    parser.add_argument(
        "--policy",
        choices=("adaptive", "random", "fixed"),
        default="adaptive",
    )

    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="out/agent.json")

    args = parser.parse_args()

    report = investigate(
        lambda e: execute_pytest(args.case, e),
        args.budget,
        args.policy,
        args.seed,
    )

    report["benchmark_case"] = args.case

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))

    for i, step in enumerate(report["history"], 1):
        print(
            f"{i:02d} {step['experiment']} "
            f"{step['result']['status']} "
            f"cost={step['cost']}"
        )

    print(f"Diagnosis: {report['diagnosis']}")
    print(f"Units: {report['spent']}/{report['budget']}")
    print("Report:", path)


if __name__ == "__main__":
    main()
