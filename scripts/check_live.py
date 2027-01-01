"""Run the flint command on projects measured by collect_roles.py and check the answer.

Projects and victims are drawn at random. Same requirements as collect_roles.py.
"""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path

from collect_roles import HERE, prepare, sandboxed


def load_usable(roles):
    """[(record, usable victims)] for every project that has any."""
    usable = []
    for path in sorted(Path(roles).glob("*.json")):
        record = json.loads(path.read_text())
        victims = [v for v in record.get("victims", []) if not v["issue"]]
        if victims:
            usable.append((record, victims))
    return usable


def investigate(record, victim, work, python, budget, extra=()):
    repo, error = prepare(record["url"], record["sha"], work, python)
    if error:
        return {"error": error}
    files = {t.split("::")[0] for t in record["tests"]}
    report = work / "tmp/report.json"
    command = ["/usr/bin/env", f"PYTHONPATH={HERE}/src:{repo}:{repo}/src", sys.executable,
               "-m", "flint.network.live", victim["victim"], "--root", str(repo),
               "--python", str(work / "venv/bin/python"), "--budget", str(budget),
               "--timeout", "30", "--output", str(report), *extra]
    for scope in sorted({f.split("/")[0] for f in files}):
        command += ["--scope", scope]
    _, log = sandboxed(work, repo, command, budget + 700)
    if not report.exists():
        return {"error": log[-500:]}
    return json.loads(report.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roles", required=True)
    parser.add_argument("--work", default="/tmp/flint-live")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--python", default="3.8")
    parser.add_argument("--budget", type=float, default=300)
    parser.add_argument("--output", default="out/live.json")
    args = parser.parse_args()
    usable = load_usable(args.roles)
    results = []
    for record, victims in random.Random(args.seed).sample(usable, min(args.count, len(usable))):
        name = record["project"]
        victim = random.Random(name).choice(victims)
        work = Path(args.work) / name
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        report = investigate(record, victim, work, args.python, args.budget)
        shutil.rmtree(work, ignore_errors=True)
        found = [p["test"] for p in report.get("polluters", [])]
        correct = bool(found) and set(found) <= set(victim["polluters"])
        results.append({"project": name, "victim": victim["victim"], "correct": correct, **report})
        print(f"{name:40} tests={len(record['tests']):<4} {'ok' if correct else 'WRONG'} "
              f"{report.get('verdict', report.get('error', ''))} {report.get('spent_seconds', 0):.1f}s",
              flush=True)
    print(f"{sum(r['correct'] for r in results)}/{len(results)} correct")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
