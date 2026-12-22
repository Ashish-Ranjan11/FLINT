"""Compare lexical, static evidence, and grounded model ranking on controlled fixtures."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from flint.assisted import ollama_client
from flint.discovery import collect_nodes
from flint.grounded import investigate_grounded
from flint.repository import RepositoryProbe


BASE = "benchmarks/grounded_cases/"
CASES = [
    ("lexical_decoys", ["benchmarks/test_llm_triage.py"],
     "benchmarks/test_llm_triage.py::test_snapshot_defaults",
     "benchmarks/test_llm_triage.py::test_z_apply_overrides"),
    ("key_identity", [BASE + "test_key_identity.py"],
     BASE + "test_key_identity.py::test_cache_default",
     BASE + "test_key_identity.py::test_z_helper"),
    ("module_identity", [BASE + "test_shared_target.py", BASE + "test_shared_mutation.py"],
     BASE + "test_shared_target.py::test_registry_defaults",
     BASE + "test_shared_mutation.py::test_z_registry_override"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--budget", type=int, default=14)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--output", default="out/grounded_evaluation.json")
    args = parser.parse_args()
    if args.repeats < 1 or args.budget < 2:
        parser.error("Require --repeats >= 1 and --budget >= 2")
    root = Path(__file__).resolve().parents[1]
    probe = RepositoryProbe(root)
    modes = ["lexical", "ast"] if args.no_llm else ["lexical", "ast", "ast_llm"]
    rows = []
    for case, scopes, target, expected in CASES:
        catalog = collect_nodes(probe, scopes)
        if target not in catalog["nodes"] or expected not in catalog["nodes"]:
            raise RuntimeError("Expected benchmark nodes missing from collection")
        for repeat in range(args.repeats):
            # Rotate policy order; all modes share the same catalog and experiment budget.
            shift = repeat % len(modes)
            for mode in modes[shift:] + modes[:shift]:
                started = perf_counter()
                model = ollama_client(args.model) if mode == "ast_llm" else None
                report = investigate_grounded(
                    probe, target, catalog, budget=args.budget, mode=mode, model_call=model,
                )
                before, after = report["original_ranking"], report["proposal_ranking"]
                report["evaluation"] = {
                    "case": case, "repeat": repeat, "mode": mode,
                    "model": args.model if model else None, "expected": expected,
                    "correct": report["candidate"] == expected,
                    "wrong_candidate": report["candidate"] not in {None, expected},
                    "rank_before": before.index(expected) + 1 if expected in before else None,
                    "rank_after": after.index(expected) + 1 if expected in after else None,
                    "seconds": round(perf_counter() - started, 3),
                }
                e = report["evaluation"]
                rows.append(report)
                print(f"{case:16} {mode:8} {report['model_audit']['status']:26} "
                      f"correct={e['correct']} rank={e['rank_before']}->{e['rank_after']} "
                      f"units={report['spent']}/{report['budget']} seconds={e['seconds']}",
                      flush=True)
    print("\nSummary:")
    for mode in modes:
        selection = [r for r in rows if r["mode"] == mode]
        print(f"{mode:8} correct={sum(r['evaluation']['correct'] for r in selection)}/{len(selection)} "
              f"wrong={sum(r['evaluation']['wrong_candidate'] for r in selection)} "
              f"abstained={sum(r['candidate'] is None for r in selection)} "
              f"mean_units={sum(r['spent'] for r in selection)/len(selection):.2f}")
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("Report:", path)


if __name__ == "__main__":
    main()
