"""Find the polluter of an order-dependent pytest test."""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from flint.access import normalize_node
from flint.network.agents import as_markdown
from flint.network.case import Case, Ledger
from flint.network.fixer import Fixer
from flint.network.orchestrator import build_network

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models"


class PytestBackend:
    """Runs each sequence in a new process and reports on its last test only."""

    def __init__(self, root, python=sys.executable, timeout=120.0):
        self.root, self.python, self.timeout = Path(root).resolve(), python, timeout

    def batch(self, sequences, targets, timeout=None, stop=False, deadline=None):
        for target in targets:
            if target.startswith(("-", "@")):  # options and @argfiles
                raise ValueError(f"Not a test path: {target}")
        limit = timeout or self.timeout
        if deadline is not None:
            limit = max(0.1, min(limit, deadline))
        total = limit * max(1, len(sequences)) + 60 if deadline is None else deadline + 1
        env = os.environ.copy()
        env.pop("PYTEST_ADDOPTS", None)
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (str(PACKAGE_ROOT), env.get("PYTHONPATH", "")) if p)
        with tempfile.TemporaryDirectory() as tmp:
            jobs, out = Path(tmp) / "jobs", Path(tmp) / "out"
            jobs.write_text("".join(
                json.dumps({"id": i, **(s if isinstance(s, dict) else {"nodes": s})}) + "\n"
                for i, s in enumerate(sequences)))
            command = [self.python, "-m", "pytest", "-q", "--rootdir", str(self.root),
                       "-p", "flint.forkserver",
                       "-p", "no:cacheprovider", "-p", "no:randomly", "-p", "no:xdist",
                       f"--flint-jobs={jobs}", f"--flint-results={out}",
                       "--flint-timeout", str(limit), *(["--flint-stop"] if stop else []), *targets]
            try:
                done = subprocess.run(command, cwd=self.root, env=env, text=True,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      timeout=total)
                output = done.stdout
            except subprocess.TimeoutExpired:
                output = "pytest did not finish in time"
            lines = []
            if out.exists():
                for line in out.read_text().splitlines():
                    try:
                        lines.append(json.loads(line))
                    except ValueError:
                        break
        if not lines:
            raise RuntimeError("pytest could not collect the tests:\n" + output[-1500:])
        return lines

    def survey(self, scope, limit=600.0):
        """Collect the scope and time every test alone. Returns ids, seconds, statuses.

        Tests not reached within the limit get the median time of the others.
        """
        tests = self.batch([], scope)[0]["collected"]
        rows = self.batch([[t] for t in tests], scope, deadline=limit)[1:]
        seconds = [sum(r["seconds"]) or self.timeout for r in rows]
        seconds += [float(np.median(seconds)) if seconds else 1.0] * (len(tests) - len(rows))
        return tests, np.array(seconds), [r["status"] for r in rows]

    def executor(self, tests, victim):
        return Executor(self, tests, victim)


class Executor:
    status = {"FAIL": True, "PASS": False}

    def __init__(self, backend, tests, victim):
        self.backend, self.tests, self.victim = backend, tests, victim
        self.deadline = None  # seconds left

    def _run(self, sequences, stop=False):
        files = sorted({n.split("::")[0] for nodes in sequences for n in nodes})
        start = time.perf_counter()
        try:
            rows = self.backend.batch(sequences, files, stop=stop, deadline=self.deadline)[1:]
        except RuntimeError:
            rows = []
        return [self.status.get(r["status"]) for r in rows], time.perf_counter() - start

    def __call__(self, order):
        results, seconds = self._run([[self.tests[i] for i in order] + [self.tests[self.victim]]])
        return results[0] if results else None, seconds

    def sweep(self, order):
        return self._run([[self.tests[i], self.tests[self.victim]] for i in order], stop=True)


def load_model(path=None):
    """The trained prior, or None when it (or xgboost) is not available."""
    folder = Path(path) if path else DEFAULT_MODEL
    if not (folder / "roles.json").exists():
        if path:
            raise FileNotFoundError(f"No trained prior in {folder}")
        return None
    try:
        from flint.prior import RolePrior
        return RolePrior.load(folder)
    except ImportError:
        return None


def investigate(root, victim, scope=(".",), budget=120.0, goal="first", model=None,
                python=sys.executable, timeout=120.0, survey_limit=600.0, fix=False):
    if not (budget > 0 and math.isfinite(budget)):
        raise ValueError("Budget must be a positive number of seconds")
    if goal not in ("first", "all"):
        raise ValueError("Goal must be 'first' or 'all'")
    root = Path(root).resolve()
    victim = normalize_node(root, victim)
    backend = PytestBackend(root, python, timeout)
    began = time.perf_counter()
    file = [victim.split("::")[0]]
    before = backend.batch([[victim]], file)[1]["status"]
    tests, seconds, _ = backend.survey(list(scope), survey_limit)
    surveyed = time.perf_counter() - began
    if victim not in tests:
        raise ValueError(f"{victim} was not collected; check the test id and --scope")
    index = tests.index(victim)
    execute = backend.executor(tests, index)
    after = backend.batch([[victim]], file)[1]["status"]
    start_up = max(0.05, execute([])[1] - seconds[index])
    case = Case(index, tests, seconds, Ledger(budget), overhead=start_up, goal=goal)
    case.note("scout", "surveyed", tests=len(tests), seconds=round(surveyed, 2))
    network = build_network(execute, model=model or load_model(), root=root,
                            fixer=Fixer(backend) if fix else None)
    if before == "PASS" and after != "PASS":
        # all runs share the disk, results are not reliable any more
        case.verdict = "STATE_LEFT_ON_DISK"
        case.note("scout", "drift", before=before, after=after)
        report = network.reporter.act(case)
    else:
        report = network.investigate(case)
    report["survey_seconds"] = round(surveyed, 3)
    return report


def main():
    parser = argparse.ArgumentParser(prog="flint", description=__doc__)
    parser.add_argument("victim", help="test that passes alone but fails in the suite")
    parser.add_argument("--root", default=".")
    parser.add_argument("--scope", action="append", help="where candidates live (repeatable)")
    parser.add_argument("--budget", type=float, default=120.0, help="seconds of test execution")
    parser.add_argument("--survey-limit", type=float, default=600.0,
                        help="seconds for timing the tests first; not part of the budget")
    parser.add_argument("--goal", choices=("first", "all"), default="first")
    parser.add_argument("--fix", action="store_true",
                        help="write a fixture that stops the pollution and test it on a copy")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--model", default=None, help="folder with a trained prior")
    parser.add_argument("--output", default="out/network.json")
    parser.add_argument("--summary", default=None, help="append a Markdown summary to this file")
    args = parser.parse_args()
    if not hasattr(os, "fork"):
        parser.exit(2, "flint: needs macOS or Linux\n")
    try:
        report = investigate(args.root, args.victim, args.scope or ["."], args.budget, args.goal,
                             load_model(args.model), args.python, args.timeout, args.survey_limit,
                             args.fix)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.exit(2, f"flint: {exc}\n")
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    text = as_markdown(report)
    print(text)
    print("Report:", path)
    if (report.get("fix") or {}).get("patch"):
        target = path.with_suffix(".patch")
        with open(target, "w", newline="") as sink:
            sink.write(report["fix"]["patch"])
        print(f"Patch:  {target} (apply with: git apply, from {Path(args.root).resolve()})")
    if args.summary:
        with open(args.summary, "a") as sink:
            sink.write(text)


if __name__ == "__main__":
    main()
