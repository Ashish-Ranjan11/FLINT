"""Evidence-preserving, local pytest repository adapter for trusted code."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

from pathlib import Path
from time import perf_counter

from flint.robust import investigate_robust


def normalize_node(root, node):
    path, delimiter, selector = node.partition("::")
    if not delimiter or not selector or not path or path.startswith("-"):
        raise ValueError("Provide an exact relative pytest node ID (file.py::test_name)")
    candidate = Path(path)
    if candidate.is_absolute():
        raise ValueError("Node file must be relative to the repository root")
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError("Node file must exist inside the repository root")
    return resolved.relative_to(root).as_posix() + "::" + selector


def outcome_of(evidence, expected, returncode):
    """Return a usable target observation only after validating the whole sequence."""
    if returncode not in {0, 1} or evidence.get("exitstatus") != returncode:
        return "ERROR", "PYTEST_SESSION_ERROR"
    if evidence.get("collected") != expected or evidence.get("started") != expected:
        return "ERROR", "EXACT_SEQUENCE_NOT_OBSERVED"

    def status(node):
        rows = [r for r in evidence.get("reports", []) if r["nodeid"] == node]
        phases = {r["phase"]: r for r in rows}
        if any(r.get("xfail") or r["outcome"] == "skipped" for r in rows):
            return "SKIP"
        if len(rows) != 3 or set(phases) != {"setup", "call", "teardown"}:
            return "ERROR"
        if phases["setup"]["outcome"] != "passed" or phases["teardown"]["outcome"] != "passed":
            return "ERROR"
        return {"passed": "PASS", "failed": "FAIL"}.get(phases["call"]["outcome"], "ERROR")

    if any(status(node) != "PASS" for node in expected[:-1]):
        return "ERROR", "PREFIX_NOT_SUCCESSFUL"
    target = status(expected[-1])
    if target not in {"PASS", "FAIL"}:
        return "ERROR", "TARGET_NOT_USABLE"
    if (returncode == 1) != (target == "FAIL"):
        return "ERROR", "RETURN_CODE_MISMATCH"
    return target, "TARGET_OBSERVED"


class RepositoryProbe:
    def __init__(self, root, python=sys.executable, timeout=60, include_output=False):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError("Repository directory does not exist")
        # Do not resolve virtualenv interpreter symlinks: doing so can change environments.
        self.python = os.path.abspath(os.path.expanduser(os.fspath(python)))
        if not Path(self.python).is_file():
            raise ValueError("Python interpreter does not exist; supply an absolute path")
        if timeout <= 0:
            raise ValueError("Timeout must be positive")
        self.timeout = timeout
        self.include_output = include_output

    def run(self, nodes, env_changes=None):
        expected = [normalize_node(self.root, node) for node in nodes]
        if not expected or len(expected) != len(set(expected)):
            raise ValueError("Supply distinct, exact test node IDs")
        env_changes = env_changes or {}
        for key in env_changes:
            if (
                not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
                or key.startswith("FLINT_PROBE_")
                or key in {"PYTHONPATH", "PYTEST_ADDOPTS", "PYTEST_PLUGINS"}
            ):
                raise ValueError("Invalid or reserved environment intervention")
        start = perf_counter()
        evidence = {}
        code = None
        output = ""
        status, reason = "ERROR", "NO_EVIDENCE"
        with tempfile.TemporaryDirectory(prefix="flint-probe-") as directory:
            tmp = Path(directory)
            report = tmp / "evidence.json"
            shutil.copyfile(
                Path(__file__).with_name("repo_probe_plugin.py"),
                tmp / "flint_probe_plugin.py",
            )
            env = os.environ.copy()
            env.update(env_changes)
            env.pop("PYTEST_ADDOPTS", None)
            env["FLINT_PROBE_NODES"] = json.dumps(expected)
            env["FLINT_PROBE_REPORT"] = str(report)
            env["PYTHONPATH"] = os.pathsep.join(
                part for part in [str(tmp), env.get("PYTHONPATH")] if part
            )
            command = [
                self.python, "-m", "pytest", "-q", "--color=no",
                "--rootdir", str(self.root), "-p", "no:xdist",
                "-p", "flint_probe_plugin", "--", *expected,
            ]
            try:
                result = subprocess.run(
                    command, cwd=self.root, env=env, capture_output=True,
                    text=True, errors="replace", timeout=self.timeout,
                )
                code = result.returncode
                output = result.stdout + result.stderr
                if report.is_file():
                    try:
                        evidence = json.loads(report.read_text(encoding="utf-8"))
                        status, reason = outcome_of(evidence, expected, code)
                    except (ValueError, KeyError, TypeError):
                        status, reason = "ERROR", "INVALID_EVIDENCE"
            except subprocess.TimeoutExpired:
                status, reason = "TIMEOUT", "PROCESS_TIMEOUT"
            except OSError:
                status, reason = "ERROR", "PROCESS_START_FAILED"

        record = {
            "nodes": expected, "status": status, "reason": reason,
            "exit_code": code, "duration_seconds": round(perf_counter() - start, 4),
            "evidence": evidence,
        }
        if self.include_output:
            record["output_tail"] = output[-8000:]
        return record

    def provenance(self):
        def git(*args):
            try:
                result = subprocess.run(
                    ["git", "-C", str(self.root), *args],
                    capture_output=True, text=True, timeout=10,
                )
                return result.stdout.strip() if result.returncode == 0 else None
            except (OSError, subprocess.TimeoutExpired):
                return None

        revision = git("rev-parse", "HEAD")
        worktree = git("status", "--porcelain")
        return {
            "root": str(self.root),
            "python": self.python,
            "revision": revision,
            "worktree_dirty": bool(worktree) if worktree is not None else None,
        }


def paired_investigation(execute, target, prefix, repeats=3):
    """Matched crossover: alternate context order between repeated pairs."""
    if repeats < 2 or prefix == target:
        raise ValueError("Use at least two repeats and distinct tests")
    history = []
    for round_no in range(repeats):
        contexts = [("isolated", [target]), ("preceded", [prefix, target])]
        if round_no % 2:
            contexts.reverse()
        for context, nodes in contexts:
            history.append({
                "round": round_no + 1,
                "context": context,
                "result": execute(nodes),
            })
    isolated = [r["result"]["status"] for r in history if r["context"] == "isolated"]
    preceded = [r["result"]["status"] for r in history if r["context"] == "preceded"]
    diagnosis = "INCONCLUSIVE"
    if set(isolated) == {"PASS"} and set(preceded) == {"FAIL"}:
        diagnosis = "ORDER_VICTIM_CANDIDATE"
    elif set(isolated) == {"FAIL"} and set(preceded) == {"PASS"}:
        diagnosis = "ORDER_BRITTLE_CANDIDATE"
    elif set(isolated) == {"PASS"} and set(preceded) == {"PASS"}:
        diagnosis = "NO_FAILURE_OBSERVED"
    elif set(isolated) == {"FAIL"} and set(preceded) == {"FAIL"}:
        diagnosis = "PERSISTENT_UNDER_TESTED_CONTEXTS"
    return {
        "mode": "matched_order_replay", "diagnosis": diagnosis,
        "spent": repeats * 3, "repeats": repeats,
        "isolated": isolated, "preceded": preceded, "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--target", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--env-key")
    parser.add_argument("--baseline")
    parser.add_argument("--variant")
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--output", default="out/repository.json")
    parser.add_argument("--include-output", action="store_true")
    parser.add_argument("--trust-repository", action="store_true")
    args = parser.parse_args()

    if not args.trust_repository:
        parser.error("Execution is not sandboxed. Inspect the code and opt in with --trust-repository.")
    if any(x is not None for x in (args.env_key, args.baseline, args.variant)):
        if not args.env_key or args.baseline is None or args.variant is None or args.baseline == args.variant:
            parser.error("Supply --env-key, --baseline and --variant with distinct values")
    probe = RepositoryProbe(args.root, args.python, args.timeout, args.include_output)
    target = normalize_node(probe.root, args.target)
    prefix = normalize_node(probe.root, args.prefix)
    if target == prefix:
        parser.error("Target and prefix must be different tests")

    if args.env_key is None:
        report = paired_investigation(probe.run, target, prefix, args.repeats)
    else:
        def execute(experiment):
            before, variant = experiment
            nodes = ([prefix] if before else []) + [target]
            return probe.run(nodes, {args.env_key: args.variant if variant else args.baseline})
        report = investigate_robust(execute, budget=args.budget)
        report["mode"] = "adaptive_order_environment"
        report["intervention"] = {
            "key": args.env_key, "baseline": args.baseline, "variant": args.variant
        }

    report.update(target=target, prefix=prefix, repository=probe.provenance())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Diagnosis: {report['diagnosis']}")
    print(f"Estimated test units: {report['spent']}")
    print("Report:", output)


if __name__ == "__main__":
    main()
