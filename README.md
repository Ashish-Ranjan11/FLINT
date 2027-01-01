<div align="center">

# FLINT

### Finds the test that breaks your flaky test

**Don't just rerun a failed test. Find out what broke it.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Pytest](https://img.shields.io/badge/Testing-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)](https://pytest.org/)
[![ci](https://img.shields.io/github/actions/workflow/status/Ashish-Ranjan11/FLINT/ci.yml?branch=main&style=flat-square&label=ci)](https://github.com/Ashish-Ranjan11/FLINT/actions/workflows/ci.yml)
![Inference](https://img.shields.io/badge/Inference-Bayesian-6F42C1?style=flat-square)
![Prior](https://img.shields.io/badge/Prior-XGBoost-E05D27?style=flat-square)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) · [CI](#github-actions) · [MCP](#mcp-server) · [Limits](#limitations)

</div>

---

## The problem

A test passes on its own and fails in the full suite. Usually an earlier test changed some shared state and never put it back. Finding which one means running the suite again and again in different orders.

Bisection is the usual shortcut: run half of the tests, and if the target still passes, that half is clean. This breaks when one test pollutes the state and a later one resets it. The half passes and the culprit is thrown away. In the real projects measured here, 38% of the order-dependent tests had another test that could hide the culprit like this.

FLINT finds the culprit, confirms it with a second run, and can write a fix that it has tested on a copy of your project.

## Quick start

Python 3.10+ on macOS or Linux. The `flint` command does not run on Windows, because it relies on `fork`. On a Mac, XGBoost also needs `brew install libomp`.

```bash
git clone https://github.com/Ashish-Ranjan11/FLINT.git
cd FLINT

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[learn,mcp]"

flint benchmarks/masked/test_checkout.py::test_full_price --scope benchmarks/masked
```

On your own project, run it from the repository root with the test that fails in the suite:

```bash
flint tests/test_orders.py::test_total --scope tests --budget 300 --fix
```

This is the report for [pythondi](https://github.com/teamhide/pythondi), one of the projects from the evaluation:

```text
Polluter confirmed after 2.7s of a 300s budget.

- Fails after tests/test_container.py::test_get
  - shared state: pythondi::Container
  - tests/test_container.py::test_clear undoes it; its reset belongs in a fixture
```

| Option | Meaning |
|:--|:--|
| `--scope` | Where the candidate tests are. Can be repeated |
| `--budget` | Seconds to spend on the search (default 120) |
| `--fix` | Write a fix, test it on a copy and save it as `out/network.patch` |
| `--goal all` | Keep looking after the first polluter |
| `--python` | Interpreter of the project under test, if it is not the current one |
| `--survey-limit` | Cap on timing the tests first, which is not part of the budget |

The full report, with every run that was made, goes to `out/network.json`.

FLINT runs your tests in your checkout, so only use it on code you trust. If a test leaves files behind that break the target, FLINT stops and reports it.

## Fixes

With `--fix`, FLINT compares memory before and after the culprit, finds the change that matters and writes a pytest fixture that puts it back:

```python
@pytest.fixture(autouse=True)
def restore_cart():
    import sys
    target = sys.modules[__name__].CART
    saved = dict(target)
    yield
    target.clear()
    target.update(saved)
```

A fix is only offered if the target passes again and no test that passed before stops passing. Your files are not changed. Apply it with `git apply out/network.patch`.

On 75 real projects kept aside for the final test, 50 (67%) got a fix that passed every check. [How it works and where it fails](docs/fixes.md)

## How it works

```mermaid
flowchart TD
    A["Scout<br/>does the target pass alone?"] --> B["Analyst<br/>which state do tests share?"]
    B --> C["Forecaster<br/>XGBoost: who pollutes, who cleans up?"]
    C --> D["Planner<br/>most information per second"]
    D --> E["Runner<br/>runs the tests"]
    E --> F{"Suspect?"}
    F -- No --> D
    F -- Yes --> G["Skeptic<br/>runs it again"]
    G -- Rejected --> D
    G -- Confirmed --> H["Medic<br/>looks for a test that cleans up"]
    H --> J["Fixer<br/>writes a fix and tests it"]
    J --> I["Reporter"]
```

Nine small agents share one case file and one time budget, and an orchestrator decides who goes next. They are ordinary Python, and none of them calls an LLM.

After each run the planner updates the probability that a test is a polluter or a cleaner, and picks between two moves:

- **Sweep:** run `[test, target]` pairs one after another in a single pytest process, each in its own fork. Nothing can be hidden, but the target runs once per pair.
- **Group:** run many tests and then the target once. This is cheaper when the target is slow, but a pass does not clear the whole group.

Part of the weight always stays on a flat prior, because the source analysis cannot see everything.

## Results

208 order-dependent tests from 95 open source projects listed in [IDoFT](https://github.com/TestingResearchIllinois/idoft). Time to a confirmed polluter, as a share of trying every test one by one (lower is better):

| Search | Quick target | 20s target | Polluter found |
|:--|--:|--:|--:|
| Binary splitting | 61% to 83% | 61% | 39% to 57% |
| Bisection, given a failing order | 36% to 51% | 36% | 86% |
| Pairs in one process, suite order | 21% to 31% | 58% | 87% to 94% |
| Pairs in one process, XGBoost order | 20% to 25% | 40% | 93% to 95% |
| **FLINT** | **20% to 26%** | **36%** | **90% to 95%** |

These searches are replayed from measured roles and run times. The model never saw the project it is scored on.

- With a quick target, most of the saving comes from running pairs in one process. FLINT is no faster than that.
- With a slow target, FLINT is ahead of every search that is not told a failing order.
- FLINT underestimates how many polluters are left after it stops.

As a check on the tool itself, `flint` was run on 12 of the 95 projects drawn at random. It named a correct polluter in all 12, in 2.5 to 8.5 seconds each after timing the tests.

[Method, full tables and limits](docs/masked_polluters.md)

## GitHub Actions

```yaml
- uses: actions/checkout@v4
- uses: actions/setup-python@v5
  with:
    python-version: "3.12"
- run: python -m pip install -e .   # your project and its test dependencies
- uses: Ashish-Ranjan11/FLINT@v1.1.0
  with:
    victim: tests/test_orders.py::test_total
    scope: tests
    budget: "300"
    fix: "true"
```

The result is added to the job summary. In this repository, the `investigate` workflow can also be started by hand.

## MCP server

`flint-mcp` lets an MCP client run FLINT. It only opens repositories under `FLINT_ALLOWED_ROOTS`.

```json
{
  "mcpServers": {
    "flint": {
      "command": "/path/to/FLINT/.venv/bin/flint-mcp",
      "env": { "FLINT_ALLOWED_ROOTS": "/path/to/your/projects" }
    }
  }
}
```

| Tool | What it does |
|:--|:--|
| `list_tests` | Lists the tests in a repository |
| `find_polluter` | Runs the whole search, with `suggest_fix` for a patch |
| `replay_order` | Runs tests in a given order and reports the last one |
| `shared_state` | Shows state that one test writes and another reads, without running them |
| `explain` | Returns the log and summary of an earlier search |

## Other parts

- [Adaptive agent](docs/adaptive_agent.md): chooses experiments to tell order, environment and interaction failures apart. This is where the project started.
- [Grounded ranking](docs/grounded_ranking.md): ranks candidates from source evidence, with an optional local model.

```text
src/flint/
├── network/        agents, orchestrator and the flint command
├── state.py        records, compares and restores state
├── fixes.py        writes fixtures and patches
├── masking.py      polluter and cleaner beliefs, choice of the next run
├── access.py       which state a test reads and writes
├── features.py     features for the model
├── prior.py        XGBoost prior and calibration
├── models/         trained prior
├── forkserver.py   pytest plugin that runs sequences in forks
├── mcp_server.py   MCP server
├── agent.py, robust.py, replay.py               adaptive agent
└── grounded.py, assisted.py, discovery.py, ...  grounded ranking
scripts/            data collection, training and evaluation
```

Run the tests with `python -m pytest tests -q`.

## Related work

- [FlaPy](https://github.com/se2p/FlaPy) and [An Empirical Study of Flaky Tests in Python](https://arxiv.org/abs/2101.09077): large-scale Python flaky-test discovery and empirical evidence.
- [iPFlakies](https://github.com/ailen-wrx/python-ipflakies): detection and repair of order-dependent flaky tests in Python.
- [FlakyDoctor: A Generic Approach to Fix Test Flakiness in Real-World Projects](https://arxiv.org/abs/2404.09398): neuro-symbolic flaky-test repair.
- [Reduction of Test Re-runs by Prioritizing Potential Order Dependent Flaky Tests](https://arxiv.org/abs/2510.26171): static-analysis-based test prioritization to reduce unnecessary execution.

FLINT adds a planner that weighs information against run time, tracks tests that can hide a polluter, and says when it could not decide.

## Limitations

- Only failures caused by one earlier test in the same process are covered. Files, databases and services that outlive the process are not.
- The analysis cannot follow state changed inside methods or extension modules.
- Forks can misbehave in suites that start threads or use a GPU.
- 46 of the 178 projects tried could not be installed or collected, so the results lean towards projects that still work.
- A suggested fix changes the tests only. Read it before you apply it.

## Roadmap

- [x] Suggest a fix and test it
- [ ] Fix several polluters in one patch
- [ ] Better estimate of the polluters still unfound
- [ ] State that survives the process, such as files and databases
- [ ] Fewer steps to add it to a failing CI job

## License

[MIT](LICENSE)

---

<div align="center">

**FLINT** · Built by [Ashish Ranjan](https://github.com/Ashish-Ranjan11)

Research prototype · software reliability × uncertainty-aware AI × autonomous diagnostics

</div>
