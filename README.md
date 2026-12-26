<div align="center">

# FLINT

### An experiment-driven AI agent for software failure diagnosis

**Don't just rerun a failed test. Find the experiment that explains it.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Pytest](https://img.shields.io/badge/Testing-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)](https://pytest.org/)
![Inference](https://img.shields.io/badge/Inference-Bayesian-6F42C1?style=flat-square)
![Planning](https://img.shields.io/badge/Planning-Information%20Gain-E05D27?style=flat-square)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-64748B?style=flat-square)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Experimental results](#experimental-results) · [Evaluation](#comparative-evaluation) · [Roadmap](#roadmap)

</div>

---

## The problem

A CI pipeline fails. The same commit passes on a rerun. Was it a regression, shared-state contamination, an environment-dependent failure, or an interaction between several conditions?

Blind retries can reveal inconsistency, but a failed or successful retry does not necessarily tell an engineer **why** the failure happened. Exhaustively exploring combinations of execution conditions can also become expensive.

FLINT investigates a different question:

> Given competing explanations for a software failure and a limited test-execution budget, which experiment should an agent perform next to reduce diagnostic uncertainty?

Instead of treating diagnosis as a single prediction, FLINT frames it as a sequential decision problem: run an experiment, observe the target test, update the candidate explanations, and choose the next experiment based on the evidence.

## Project snapshot

| Metric | Verified result |
|:--|--:|
| Automated tests | **12 passed** |
| Controlled diagnostic mechanisms correctly identified | **5 / 5** |
| Planned budget per controlled investigation | 16 units |
| Mean units consumed across the five controlled cases | **5 / 16** |
| Total units consumed across those cases | **25 / 80** |

These are results from locally executed, deliberately constructed pytest benchmarks. They are not estimates of real-world accuracy, savings against another policy, or production CI performance.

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

## Agent network

For order-dependent failures FLINT runs a small network of agents that share one time budget.

| Agent | Job |
|:--|:--|
| Scout | Checks that the victim really passes on its own |
| Analyst | Reads the source for state one test writes and the victim reads |
| Forecaster | Estimates who is likely to pollute or clean up, using XGBoost |
| Planner | Picks the run worth the most information per second |
| Runner | Executes it in a new process |
| Skeptic | Re-runs a suspect before it is reported |
| Medic | Looks for an existing test that undoes the damage |
| Reporter | Writes the result and what is still unknown |

None of the agents call an LLM. An MCP server is included for clients that want to use FLINT as a tool.

Searches such as bisection treat a passing group of tests as clean. This is wrong if one test pollutes shared state and a later one resets it, so FLINT tracks both polluters and cleaners.

```bash
python -m pip install -e ".[learn,mcp]"
flint benchmarks/masked/test_checkout.py::test_full_price --scope benchmarks/masked --budget 60 --goal all
flint-mcp   # MCP server over stdio; set FLINT_ALLOWED_ROOTS to the repositories it may open
```

The example suite passes in its default order, but the target fails in others.

`action.yml` runs the same investigation in GitHub Actions, and `.github/workflows/investigate.yml` starts one by hand.

On 208 order-dependent tests from 95 open source projects, FLINT needed 20% to 26% of the time it takes to try every test one by one, and 36% when the target test itself takes 20 seconds. Binary splitting found a polluter for only 39% to 57% of them. In 38% of the cases another test was able to hide the polluter. Most of the saving comes from running isolated pairs in one process, not from the model. [Method, results and limits](docs/masked_polluters.md).

Tests run for real, in your checkout. Timing them first is not part of the budget (`--survey-limit` caps it). If a test leaves files behind that break the victim, FLINT stops and reports it.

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

All 12 automated tests passed in the recorded local run, including replay validation, live diagnostic classification, budget enforcement, error handling, information-gain checks and fixed-policy coverage.

The remaining budget is unused capacity, **not a measured speedup over a baseline**. The five fixtures are deterministic and deliberately aligned with the structured hypothesis space; they establish implementation correctness on controlled cases, not generalization.

## Quick start

**Requirements:** Python 3.10+, Git, and a virtual environment. No GPU or paid model API is required for the current implementation.

```bash
git clone https://github.com/Ashish-Ranjan11/FLINT.git
cd FLINT

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -e .
python -m pytest tests/ -v
```

On Windows PowerShell, activate the environment with `\.venv\Scripts\Activate.ps1` instead of the macOS/Linux activation command.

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

## Repository structure

```text
FLINT/
├── benchmarks/
│   ├── test_agent_cases.py      # Controlled diagnostic mechanisms
│   └── test_currency.py         # Shared-state replay benchmark
├── scripts/
│   └── evaluate.py              # Matched-policy simulation harness
├── src/
│   └── flint/
│       ├── __init__.py
│       ├── agent.py             # Inference, planning and execution
│       └── replay.py            # Pairwise order-dependent replay
├── tests/
│   ├── test_agent.py            # Live diagnosis and budget checks
│   ├── test_policy.py           # Fixed-policy validation
│   └── test_replay.py           # Replay correctness
├── .gitignore
├── pyproject.toml
└── README.md
```

## Related work and research positioning

FLINT builds on an established field rather than claiming to invent flaky-test detection, automated repair or agentic CI investigation.

- [FlaPy](https://github.com/se2p/FlaPy) and [An Empirical Study of Flaky Tests in Python](https://arxiv.org/abs/2101.09077) — large-scale Python flaky-test discovery and empirical evidence.
- [iPFlakies](https://github.com/ailen-wrx/python-ipflakies) — detection and repair of order-dependent flaky tests in Python.
- [FlakyDoctor: A Generic Approach to Fix Test Flakiness in Real-World Projects](https://arxiv.org/abs/2404.09398) — neuro-symbolic flaky-test repair.
- [Reduction of Test Re-runs by Prioritizing Potential Order Dependent Flaky Tests](https://arxiv.org/abs/2510.26171) — static-analysis-based test prioritization to reduce unnecessary execution.

The proposed contribution is a budget-aware **sequential diagnostic policy** that selects interventions to discriminate between competing failure explanations, preserves an experiment trace, and abstains when its model does not provide sufficient support. Whether this approach offers a distinct research advantage remains an empirical question requiring broader literature review, stronger baselines and external validation.

## Roadmap

- [x] Process-isolated pytest replay and order-dependence candidate detection
- [x] Controlled order, environment, interaction and persistent failure fixtures
- [x] Bayesian hypothesis updates and budget-aware experiment selection
- [x] Target-specific outcome parsing and structured investigation records
- [x] Random and fixed-policy baselines, with a simulation evaluation harness
- [ ] Analyze matched-budget results and investigate policy failure modes
- [ ] Expand interventions and learn or calibrate observation likelihoods
- [ ] Evaluate on real Python flaky-test cases with environment reproducibility checks
- [ ] Add source-code and dependency analysis for candidate generation
- [ ] Integrate LLM-assisted hypothesis generation with constrained tools
- [ ] Validate proposed repairs through regression tests and counterfactual experiments
- [x] Agent network, MCP server and GitHub Actions integration
- [x] Train and evaluate the XGBoost role prior
- [x] Evaluate on real order-dependent tests from IDoFT

## Limitations and responsible execution

FLINT remains a research prototype. Its current hypothesis space and likelihoods are hand-designed; its benchmark suite is small; its budget is an estimated test-execution count rather than wall-clock or monetary cost; and its greedy policy may select suboptimal sequences. An incorrect hypothesis can receive high posterior support when the true mechanism is absent or the assumed observation model is wrong.

Fresh subprocesses isolate Python memory across runs, but **they are not a security sandbox**. Run FLINT only against trusted test code in an appropriate development environment. The current tool does not automatically edit repositories, push changes, or execute untrusted code inside a hardened container.

---

<div align="center">

**FLINT** · Built by [Ashish Ranjan](https://github.com/Ashish-Ranjan11)

Research prototype — software reliability × uncertainty-aware AI × autonomous diagnostics

</div>
