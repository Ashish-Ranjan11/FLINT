# Adaptive agent

The first part of FLINT. Given a fixed set of explanations for a failure, it chooses which experiment to run next. The noise-aware version is in `flint.robust`.

## Architecture

```mermaid
flowchart TD
    A["Target test and execution context"] --> B["Candidate hypotheses + prior beliefs"]
    B --> C["Enumerate affordable experiments"]
    C --> D["Expected information gain / cost"]
    D --> E["Execute selected experiment<br/>in a fresh Python process"]
    E --> F["Parse target outcome<br/>PASS / FAIL / ERROR / TIMEOUT"]
    F --> G["Update posterior beliefs<br/>and remaining budget"]
    G --> H{"Stopping criteria met<br/>or budget exhausted?"}
    H -- No --> C
    H -- Yes --> I["Supported hypothesis<br/>or INCONCLUSIVE"]
    I --> J["JSON evidence trail"]
```

| Component | Implementation |
|:--|:--|
| Replay engine | Isolated pytest subprocesses and forward/reverse test-order comparisons |
| Experiment executor | Controlled order and environment interventions; targeted JUnit XML parsing |
| Inference engine | Discrete Bayesian belief updates |
| Decision policy | Greedy expected information gain per estimated test-execution unit |
| Budget controller | Affordable action filtering and early stopping |
| Evidence layer | Per-experiment results, cost, likelihood-based posterior and captured output |
| Evaluation harness | Adaptive, random and fixed policies under matched simulation settings |

The current implementation is an autonomous **statistical decision-making agent**. An LLM does not generate hypotheses or repair code.

## How it works

### 1. Represent competing explanations

The initial hypothesis space contains five structured mechanisms and an unmodelled alternative:

| Hypothesis | Interpretation |
|:--|:--|
| `stable` | No failure expected under the modelled conditions |
| `order` | Failure depends on a preceding test |
| `environment` | Failure depends on an environment setting |
| `interaction` | Both the preceding test and environment setting are required |
| `persistent` | Failure is expected across all modelled conditions |
| `unmodelled` | A simple stochastic fallback for observations not explained by the structured candidates |

A stable classification is evidence limited to the modelled conditions—not proof that a test can never fail. Likewise, an unmodelled mechanism may resemble a known hypothesis on a small subset of experiments.

### 2. Select an informative experiment

For each affordable action $a$, FLINT computes expected information gain over the current hypothesis distribution.

$$
\mathrm{EIG}(a) = H(b) - \sum_{o\in\{\mathrm{PASS},\mathrm{FAIL}\}} P(o\mid a,b)\,H(b_{a,o})
$$

The adaptive policy selects:

$$
a^* = \arg\max_{a\,\in\,\mathcal{A}_{\mathrm{affordable}}}
\frac{\mathrm{EIG}(a)}{c(a)}
$$

Here, $b$ is the current belief distribution, $H$ is Shannon entropy, and $c(a)$ is the estimated number of selected test executions. Running the target alone costs one unit; including the preceding test costs two.

The current implementation uses a greedy one-step lookahead rather than claiming a globally optimal strategy.

### 3. Execute interventions and update beliefs

FLINT runs selected tests in fresh Python processes. It then updates the probability assigned to each hypothesis:

$$
P(h\mid o,a) = \frac{P(o\mid h,a)P(h)}{\sum_{h'}P(o\mid h',a)P(h')}
$$

Initial priors are uniform. Structured hypotheses currently use assumed failure probabilities of 0.98 or 0.02 depending on the intervention, while the unmodelled alternative assigns 0.5. Errors and timeouts consume budget but do not update beliefs as passing or failing assertions.

### 4. Stop or abstain

The planner stops when a structured candidate crosses the configured posterior threshold (0.90 by default) after observing at least two distinct experimental contexts, or when the budget is exhausted.

If those criteria are not met, the engine produces `INCONCLUSIVE`. A supported hypothesis is still conditional on the model and evidence; its posterior is **not yet calibrated real-world confidence**.

## A diagnostic investigation

Consider a failure that only occurs when a particular test runs first **and** a strict environment setting is enabled.

| Intervention | Normal environment | Strict environment |
|:--|:--:|:--:|
| Target runs alone | PASS | PASS |
| Preceding test runs first | PASS | **FAIL** |

A single failing run cannot isolate the interaction. FLINT selects interventions to distinguish it from simple order dependence or environment dependence.

An observed execution from the controlled interaction benchmark:

```text
01  polluter_first=False  strict=True   PASS  cost=1
02  polluter_first=True   strict=False  PASS  cost=2
03  polluter_first=True   strict=True   FAIL  cost=2
04  polluter_first=False  strict=True   PASS  cost=1

Diagnosis: interaction
Units: 6/16
Report: out/interaction.json
```

The agent reached the correct controlled diagnosis using six test-execution units. The underlying benchmark case is passed to the executor, not to the adaptive policy.

## Results on the controlled cases

| Metric | Verified result |
|:--|--:|
| Controlled diagnostic mechanisms correctly identified | **5 / 5** |
| Planned budget per controlled investigation | 16 units |
| Mean units consumed across the five controlled cases | **5 / 16** |
| Total units consumed across those cases | **25 / 80** |

These are results from locally executed, deliberately constructed pytest benchmarks. They are not estimates of real-world accuracy, savings against another policy, or production CI performance.

## Experimental results

### Controlled live pytest benchmarks

The following results were observed on a Mac running Python 3.11.9 and pytest 9.2.0.

| Ground truth | FLINT diagnosis | Units used / 16 | Correct |
|:--|:--|--:|:--:|
| Stable | Stable | 6 | Yes |
| Order | Order | 5 | Yes |
| Environment | Environment | 4 | Yes |
| Interaction | Interaction | 6 | Yes |
| Persistent | Persistent | 4 | Yes |
| **Total** | **5 / 5** | **25 / 80** | **5 / 5** |

The remaining budget is unused capacity, **not a measured speedup over a baseline**. The five fixtures are deterministic and deliberately aligned with the structured hypothesis space; they establish implementation correctness on controlled cases, not generalization.

## Usage

### Run a two-test diagnostic replay

```bash
python -m flint.replay \
  benchmarks/test_currency.py::test_export_usd \
  benchmarks/test_currency.py::test_default_currency
```

This runs the tests individually and in both orders, producing a structured report at `out/replay.json`. A positive diagnosis is an order-dependence **candidate**, not an independently confirmed source-level defect.

### Run the adaptive agent

```bash
python -m flint.agent \
  --case interaction \
  --policy adaptive \
  --budget 16 \
  --output out/interaction.json
```

Supported controlled cases: `stable`, `order`, `environment`, `interaction`, and `persistent`.

Run the same controlled case using a different decision policy:

```bash
python -m flint.agent --case interaction --policy random --budget 16 --seed 42
python -m flint.agent --case interaction --policy fixed --budget 16
```

### Inspect the evidence

```bash
python -m json.tool out/interaction.json
```

The investigation report preserves the selected policy, estimated budget, final diagnosis, posterior beliefs, and an ordered history of experiments with outcomes and execution details.

## Comparative evaluation

FLINT includes a reproducible evaluation harness designed to compare three policies under matched execution budgets, seeded stochastic observations, and equivalent stopping rules.

| Policy | Strategy |
|:--|:--|
| Random | Uniform random selection among affordable experiments |
| Fixed | Systematic cycling through the intervention combinations |
| Adaptive | Maximum expected information gain per estimated execution unit |

The simulator also deliberately includes two failure mechanisms that are absent from the agent's hypothesis space: either-condition and exclusive-condition failures.

| Evaluation dimension | Values |
|:--|:--|
| Failure mechanisms | 5 known + 2 out-of-model |
| Execution budgets | 4, 8, 12, 16 units |
| Noise profiles | Clean, noisy, severe |
| Policies | Random, fixed, adaptive |
| Seeds in full run | 100 |
| Investigations in full run | **25,200 simulated investigations** |

The noisy profile flips outcomes with probability 0.15. The severe profile uses a 0.30 flip probability after a 0.05 probability of an infrastructure error. Matched random streams are indexed by case, seed, intervention and observation count.

**Quick evaluation:**

```bash
python scripts/evaluate.py --seeds 10
```

**Full evaluation:**

```bash
python scripts/evaluate.py --seeds 100
```

Outputs:

- `out/evaluation.csv` — per-investigation records.
- `out/evaluation_summary.json` — grouped accuracy, wrong-diagnosis rate, abstention rate, mean execution units and mean experiment count.

Performance comparisons and claims of policy superiority are intentionally deferred until the evaluation results have been inspected. Simulated investigations are not equivalent to real repository or CI runs.
