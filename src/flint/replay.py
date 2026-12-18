import argparse
import json
import os
import subprocess
import sys

from pathlib import Path
from time import perf_counter


def run_tests(nodes, timeout=30):
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--color=no",
        "-p",
        "no:cacheprovider",
        *nodes,
    ]

    env = os.environ.copy()
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env.pop("PYTEST_ADDOPTS", None)

    start = perf_counter()

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout,
        )

        code = result.returncode
        status = {
            0: "PASS",
            1: "FAIL",
        }.get(code, "ERROR")

        stdout = result.stdout
        stderr = result.stderr

    except subprocess.TimeoutExpired:
        code = None
        status = "TIMEOUT"
        stdout = ""
        stderr = f"Execution exceeded {timeout} seconds"

    return {
        "nodes": nodes,
        "command": command,
        "status": status,
        "exit_code": code,
        "duration_seconds": round(
            perf_counter() - start, 3
        ),
        "stdout": stdout,
        "stderr": stderr,
    }


def diagnose(a, b):
    if a == b:
        raise ValueError("Choose two different tests")

    runs = {
        "isolated_a": run_tests([a]),
        "isolated_b": run_tests([b]),
        "forward": run_tests([a, b]),
        "reverse": run_tests([b, a]),
    }

    pattern = tuple(
        run["status"] for run in runs.values()
    )

    direction = {
        ("PASS", "PASS", "FAIL", "PASS"): [a, b],
        ("PASS", "PASS", "PASS", "FAIL"): [b, a],
    }.get(pattern)

    return {
        "classification": (
            "ORDER_DEPENDENCE_CANDIDATE"
            if direction
            else "INCONCLUSIVE"
        ),
        "suspected_sequence": direction,
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(
        description="FLINT failure reproduction engine"
    )

    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument(
        "--output",
        default="out/replay.json",
    )

    args = parser.parse_args()
    report = diagnose(args.a, args.b)

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nFLINT | Failure Diagnostics\n")

    for name, run in report["runs"].items():
        print(
            f"{name:15} {run['status']:8} "
            f"{run['duration_seconds']}s"
        )

    print(f"\nDiagnosis: {report['classification']}")
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
