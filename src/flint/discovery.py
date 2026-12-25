"""Budget-constrained discovery of candidate preceding tests."""
import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from flint.repository import RepositoryProbe, normalize_node

VALID = {"PASS", "FAIL"}
P_FLIP_IF_RELATION = 0.90
P_FLIP_IF_UNRELATED = 0.05


def collect_nodes(probe, scopes):
    """Collect exact node IDs; errors are not an empty successful catalog."""
    paths = []
    for scope in scopes:
        path = Path(scope)
        if path.is_absolute() or scope.startswith("-"):
            raise ValueError("Collection scopes must be relative paths")
        resolved = (probe.root / path).resolve()
        if not resolved.is_relative_to(probe.root) or not resolved.exists():
            raise ValueError("Collection scope must exist within the repository")
        paths.append(resolved.relative_to(probe.root).as_posix() or ".")
    started = perf_counter()
    with tempfile.TemporaryDirectory(prefix="flint-collection-") as tmp_name:
        tmp = Path(tmp_name)
        report = tmp / "catalog.json"
        shutil.copyfile(
            Path(__file__).with_name("collection_plugin.py"),
            tmp / "flint_collection_plugin.py",
        )
        env = os.environ.copy()
        env.pop("PYTEST_ADDOPTS", None)
        env["FLINT_DISCOVERY_REPORT"] = str(report)
        env["PYTHONPATH"] = os.pathsep.join(
            part for part in (str(tmp), env.get("PYTHONPATH")) if part
        )
        command = [
            probe.python, "-m", "pytest", "--collect-only", "-q", "--color=no",
            "--rootdir", str(probe.root), "-p", "no:xdist",
            "-p", "flint_collection_plugin", "--", *paths,
        ]
        try:
            result = subprocess.run(
                command, cwd=probe.root, env=env, capture_output=True,
                text=True, errors="replace", timeout=probe.timeout,
            )
            if result.returncode != 0 or not report.is_file():
                raise RuntimeError(f"Pytest collection failed (exit {result.returncode})")
            raw = json.loads(report.read_text(encoding="utf-8"))
            if not isinstance(raw, list) or not all(isinstance(n, str) for n in raw):
                raise RuntimeError("Invalid collection evidence")
            nodes = list(dict.fromkeys(normalize_node(probe.root, n) for n in raw))
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Pytest collection timed out") from exc
    return {
        "nodes": nodes,
        "scopes": paths,
        "duration_seconds": round(perf_counter() - started, 4),
    }


def tokens(node):
    return set(re.findall(r"[a-z][a-z0-9]*", node.lower())) - {"test", "tests", "py"}


def rank_candidates(target, catalog, limit=80):
    if limit < 1:
        raise ValueError("Candidate limit must be positive")
    target_file = Path(target.split("::", 1)[0])
    target_words = tokens(target)
    ranked = []
    for node in sorted(set(catalog) - {target}):
        file = Path(node.split("::", 1)[0])
        words = tokens(node)
        union = words | target_words
        overlap = len(words & target_words) / len(union) if union else 0.0
        # A transparent relevance heuristic, not a learned probability.
        same_file = file == target_file
        same_directory = file.parent == target_file.parent
        score = 0.55 * same_file + 0.20 * same_directory + 0.25 * overlap
        ranked.append({
            "nodeid": node, "relevance": score,
            "same_file": same_file, "same_directory": same_directory,
            "prior": 0.08 + 0.12 * score,
        })
    return sorted(ranked, key=lambda r: (-r["relevance"], r["nodeid"]))[:limit]


def update_probability(prior, flipped):
    a = P_FLIP_IF_RELATION if flipped else 1 - P_FLIP_IF_RELATION
    b = P_FLIP_IF_UNRELATED if flipped else 1 - P_FLIP_IF_UNRELATED
    return prior * a / (prior * a + (1 - prior) * b)


def binary_entropy(p):
    return -sum(v * math.log2(v) for v in (p, 1 - p) if v > 0)


def information_gain(p):
    q = p * P_FLIP_IF_RELATION + (1 - p) * P_FLIP_IF_UNRELATED
    return max(0.0, binary_entropy(p) - (
        q * binary_entropy(update_probability(p, True))
        + (1 - q) * binary_entropy(update_probability(p, False))
    ))


def discover(execute, target, ranked, budget=32, policy="adaptive", seed=42,
             confirmations=3, max_pairs=6):
    """Find the first supported candidate, recording every matched comparison."""
    if budget < 2 or confirmations < 2 or max_pairs < confirmations:
        raise ValueError("Require budget >= 2 and max_pairs >= confirmations >= 2")
    if policy not in {"adaptive", "static", "random"}:
        raise ValueError("Unsupported search policy")
    if any(r["nodeid"] == target for r in ranked):
        raise ValueError("Target cannot be its own preceding test")
    if len({r["nodeid"] for r in ranked}) != len(ranked):
        raise ValueError("Candidates must be unique")
    if any(not 0 < r["prior"] < 1 for r in ranked):
        raise ValueError("Candidate priors must be strictly between zero and one")

    rng = random.Random(seed)
    states = [
        {**candidate, "posterior": candidate["prior"], "pairs": 0,
         "valid_pairs": 0, "flips": 0, "observations": []}
        for candidate in ranked
    ]
    history = []
    spent = 0
    baseline = None
    conclusion = "INCONCLUSIVE"
    reason = "BUDGET_EXHAUSTED"
    winner = None

    def run(nodes):
        nonlocal spent
        if spent + len(nodes) > budget:
            raise RuntimeError("Internal budget violation")
        result = execute(nodes)
        spent += len(nodes)
        return result

    # Two agreeing isolated outcomes establish a provisional direction.
    for _ in range(2):
        result = run([target])
        history.append({"kind": "baseline", "result": result})
    baselines = [r["result"]["status"] for r in history]
    if len(set(baselines)) != 1 or baselines[0] not in VALID:
        reason = "UNSTABLE_OR_INVALID_BASELINE"
    else:
        baseline = baselines[0]
        while spent + 3 <= budget:
            available = [s for s in states if s["pairs"] < max_pairs]
            if not available:
                reason = "CANDIDATES_EXHAUSTED"
                break

            # Identical confirmation rule across all policies. A prior flip
            # triggers another paired comparison, not a diagnosis.
            promising = [
                s for s in available
                if s["observations"] and s["observations"][-1]
                and s["posterior"] >= 0.5
            ]
            if promising:
                chosen = max(promising, key=lambda s: s["posterior"])
            elif policy == "adaptive":
                chosen = max(available, key=lambda s: information_gain(s["posterior"]) / 3)
            else:
                least = min(s["pairs"] for s in available)
                pool = [s for s in available if s["pairs"] == least]
                chosen = pool[0] if policy == "static" else rng.choice(pool)

            candidate = chosen["nodeid"]
            before_probability = chosen["posterior"]
            # Alternate isolated-first and preceded-first in matched pairs.
            order = ("isolated", "preceded") if chosen["pairs"] % 2 == 0 else ("preceded", "isolated")
            pair = {}
            for context in order:
                nodes = [target] if context == "isolated" else [candidate, target]
                pair[context] = run(nodes)
            chosen["pairs"] += 1
            control = pair["isolated"]["status"]
            treatment = pair["preceded"]["status"]
            record = {
                "kind": "matched_pair", "candidate": candidate,
                "order": list(order), "results": pair, "prior": before_probability,
                "information_gain_per_unit": information_gain(before_probability) / 3,
                "posterior": before_probability, "valid": False,
            }
            history.append(record)

            # A drifted target control invalidates the assumed direction.
            if control in VALID and control != baseline:
                reason = "BASELINE_DRIFT"
                break
            if control not in VALID or treatment not in VALID:
                continue

            flipped = treatment != control
            chosen["valid_pairs"] += 1
            chosen["flips"] += int(flipped)
            chosen["observations"].append(flipped)
            chosen["posterior"] = update_probability(before_probability, flipped)
            record.update(valid=True, flipped=flipped, posterior=chosen["posterior"])

            if (
                chosen["flips"] >= confirmations
                and chosen["observations"][-2:] == [True, True]
                and chosen["posterior"] >= 0.90
            ):
                conclusion = (
                    "ORDER_VICTIM_CANDIDATE" if baseline == "PASS"
                    else "ORDER_BRITTLE_CANDIDATE"
                )
                reason = "REPEATED_MATCHED_FLIPS"
                winner = candidate
                break

    return {
        "policy": policy, "budget": budget, "spent": spent,
        "target": target, "baseline": baseline, "diagnosis": conclusion,
        "reason": reason, "candidate": winner,
        "candidate_states": states, "history": history,
        "model": {
            "p_flip_if_relation": P_FLIP_IF_RELATION,
            "p_flip_if_unrelated": P_FLIP_IF_UNRELATED,
            "posterior_threshold": 0.90, "minimum_flips": confirmations,
            "max_pairs_per_candidate": max_pairs,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--scope", action="append", default=None)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument("--policy", choices=("adaptive", "static", "random"), default="adaptive")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--output", default="out/discovery.json")
    parser.add_argument("--trust-repository", action="store_true")
    args = parser.parse_args()
    if not args.trust_repository:
        parser.error("Collection and execution run project code. Inspect it and opt in with --trust-repository.")
    probe = RepositoryProbe(args.root, args.python, args.timeout)
    target = normalize_node(probe.root, args.target)
    try:
        catalog = collect_nodes(probe, args.scope or ["."])
    except (RuntimeError, OSError, ValueError) as exc:
        parser.error(str(exc))
    ranked = rank_candidates(target, catalog["nodes"], args.limit)
    report = discover(probe.run, target, ranked, args.budget, args.policy, args.seed)
    report["catalog"] = catalog
    report["shortlisted"] = len(ranked)
    report["repository"] = probe.provenance()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Catalog: {len(catalog['nodes'])} tests | shortlisted: {len(ranked)}")
    print(f"Diagnosis: {report['diagnosis']} ({report['reason']})")
    print(f"Candidate: {report['candidate']}")
    print(f"Test units: {report['spent']}/{report['budget']}")
    print("Report:", output)


if __name__ == "__main__":
    main()
