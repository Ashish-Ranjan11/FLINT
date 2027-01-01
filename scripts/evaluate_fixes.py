"""Ask flint for a fix on real projects and count how many pass every check.

Projects are shuffled once: the first 20 were used during development, and only
the others count as the result. One random victim per project.
"""
import argparse
import concurrent.futures
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from check_live import investigate, load_usable

DEVELOPMENT = 20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roles", required=True)
    parser.add_argument("--part", choices=("development", "test"), required=True)
    parser.add_argument("--work", default="/tmp/flint-fixes")
    parser.add_argument("--output", default="out/fixes")
    parser.add_argument("--python", default="3.8")
    parser.add_argument("--budget", type=float, default=300)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    projects = load_usable(args.roles)
    random.Random("fixes").shuffle(projects)
    chosen = projects[:DEVELOPMENT] if args.part == "development" else projects[DEVELOPMENT:]
    out = Path(args.output) / args.part
    out.mkdir(parents=True, exist_ok=True)

    def one(item):
        record, victims = item
        target = out / f"{record['project']}.json"
        if not target.exists():
            victim = random.Random(record["project"]).choice(victims)
            work = Path(args.work) / record["project"]
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True)
            report = investigate(record, victim, work, args.python, args.budget, ["--fix"])
            shutil.rmtree(work, ignore_errors=True)
            target.write_text(json.dumps({
                "project": record["project"], "truth": victim["polluters"],
                "maskable": any(victim["cleaners"].values()), **report}))
        result = json.loads(target.read_text())
        fix = result.get("fix") or {}
        print(f"{result['project']:40} {result.get('verdict', 'ERROR'):20} {fix.get('status', '-'):10} "
              f"{', '.join(fix.get('state', []))[:70]} {'' if fix.get('patch') else fix.get('reason', '')[:80]}",
              flush=True)
        return result

    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(one, chosen))
    fixes = [r.get("fix") or {} for r in results]
    print("Verdicts:", dict(Counter(r.get("verdict", "ERROR") for r in results)))
    print("Fixes:", dict(Counter(f.get("status", "none") for f in fixes)), "of", len(results))
    verified = [f for f in fixes if f.get("status") == "VERIFIED"]
    print("Verified with a full suite comparison:", sum(f["suite_checked"] for f in verified))
    print("Cause named:", sum(bool(f.get("state")) for f in fixes))
    print("Victims with a cleaner:", sum(r["maskable"] for r in results))


if __name__ == "__main__":
    main()
