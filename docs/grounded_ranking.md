# Grounded candidate ranking

## Motivation

The Stage 7 local Qwen2.5 3B evaluation reported 0/3 correct for each of
the lexical and model-assisted policies at 14 execution units. At 20 units
both achieved 3/3 correct, and both ranked the actual mutation fourth.
The model returned a rank action without inspecting any candidate and
omitted the actual mutation. Therefore valid action syntax is not evidence
of useful model reasoning.

## Method

The new optional ranking module builds approximate Python AST profiles of
the target's reads and candidates' writes. Resource identities include a
module, binding, and access path; literal keys are represented by hashes.
Explicit module aliases, absolute from-imports, local shadowing, common
receiver mutations, and same-module helper calls (up to three levels) are
handled. Three static evidence tiers separate exact overlaps, wildcard or
ancestor overlaps, and no detected overlap. The lexical score remains a
within-tier tie breaker. Tier weights and priors are hand-designed, not
trained or calibrated.

The optional local model sees only bounded candidate labels, tiers, and
structured evidence (resource identifiers, line references, helper names).
It must inspect every alias it ranks; malformed or uninspected proposals
revert to the AST ranking. A valid proposal may reorder candidates within
a tier but cannot override a higher tier. Model acceptance is a protocol
result, not a finding of causality. Identifiers and hashes are not a privacy
guarantee: use trusted repositories and a local model.

All modes use the same existing matched-experiment discovery engine,
budget, and confirmation rules. Three observed matched flips are required
for a candidate diagnosis. Static profiling and model turns do not count
as test-execution units, so elapsed time is also measured.

## Evaluation

Run from the repository root with the project's Python environment:
```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest tests/ -v
python scripts/evaluate_grounded.py --budget 14 --repeats 1 --no-llm
python scripts/evaluate_grounded.py --model qwen2.5:3b --budget 14 --repeats 3 --output out/grounded_evaluation_llm.json
```

The controlled fixtures evaluate lexical decoys, key identity/local
shadowing/helper calls, and cross-module state identity. Expected culprit
IDs are used only for evaluation, not passed into the ranker or model.
Use mode `ast` without Ollama, or `ast_llm` for optional reranking.

## Limitations

This is a lightweight heuristic, not sound interprocedural alias analysis.
Dynamic imports, relative imports, arbitrary local aliases, fixtures,
object identities through parameters, computed keys, external state, and
arbitrary call side effects may be missed or misrepresented. Literal key
hashing does not model all Python equality rules. The lexical shortlist
still bounds coverage. Missing evidence is not evidence of independence.
The controlled fixtures intentionally exercise the representation and do
not establish generalization to real repositories. The diagnosis remains
a candidate relation, not an independently proven root cause or repair.
