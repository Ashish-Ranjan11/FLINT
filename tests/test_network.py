import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from flint.masking import outcome
from flint.network import Case, Ledger, build_network
from flint.network.agents import as_markdown
from flint.network.live import investigate

ROOT = Path(__file__).resolve().parents[1]
VICTIM = "benchmarks/masked/test_checkout.py::test_full_price"


class Execute:
    def __init__(self, run):
        self.run = run

    def __call__(self, order):
        return self.run(order), 0.5 + 0.1 * (len(order) + 1)


class SweepingExecute(Execute):
    def sweep(self, order):
        results = []
        for t in order:
            results.append(self.run([t]))
            if results[-1]:
                break
        return results, 0.5 + 0.2 * len(results)


def simulate(roles, budget=500.0, goal="first", flaky=None, sweeps=False, **options):
    """roles covers the candidates; the victim is added as the last test."""
    roles = list(roles) + [0]
    seconds = np.full(len(roles), 0.1)
    calls = []

    def run(order):
        calls.append(order)
        result = outcome(roles, order)
        if flaky is not None:
            result = flaky(order, result, len(calls))
        return result

    execute = (SweepingExecute if sweeps else Execute)(run)
    case = Case(len(roles) - 1, [f"t::{i}" for i in range(len(roles))], seconds,
                Ledger(budget), overhead=0.5, goal=goal)
    return build_network(execute, **options).investigate(case), calls


def test_finds_a_polluter_that_cleaners_hide():
    report, _ = simulate([0, 1, 0, 2, 2, 0, 2, 0])
    assert report["verdict"] == "POLLUTER_CONFIRMED"
    assert [p["test"] for p in report["polluters"]] == ["t::1"]


@pytest.mark.parametrize("sweeps", [False, True])
@pytest.mark.parametrize("seed", range(12))
def test_goal_all_reports_only_real_polluters(seed, sweeps):
    rng = np.random.default_rng(seed)
    roles = rng.choice(3, 20, p=[0.8, 0.1, 0.1])
    roles[rng.integers(20)] = 1
    report, _ = simulate(roles, goal="all", sweeps=sweeps)
    found = {int(p["test"].split("::")[1]) for p in report["polluters"]}
    assert found <= set(np.flatnonzero(roles == 1))
    assert found


def test_never_spends_more_than_the_budget():
    for budget in (0.1, 0.7, 1.5, 3, 6):
        report, _ = simulate([0] * 20 + [1] + [2] * 5, budget=budget)
        assert report["spent_seconds"] <= budget + 1e-6


def test_sweep_that_cannot_run_ends_the_search():
    report, _ = simulate([1, 0, 0, 0], sweeps=True, flaky=lambda o, r, n: None if o else r)
    assert report["polluters"] == []
    assert report["verdict"] == "INCONCLUSIVE"


def test_victim_that_fails_alone_is_not_searched():
    report, calls = simulate([1, 0], flaky=lambda *_: True)
    assert report["verdict"] == "FAILS_ALONE"
    assert len(calls) == 2


def test_errors_do_not_become_evidence():
    report, _ = simulate([1, 0, 0], flaky=lambda o, r, n: None if o else r)
    assert report["polluters"] == []
    assert report["verdict"] in ("RUNS_KEEP_ERRORING", "NO_POLLUTER_FOUND")


def test_skeptic_rejects_a_one_off_failure():
    singles = {}

    def once(order, result, _):
        if len(order) == 1:
            singles[order[0]] = singles.get(order[0], 0) + 1
            return singles[order[0]] == 1
        return bool(order)

    report, _ = simulate([0, 0, 0], flaky=once)
    assert report["polluters"] == []


def test_live_investigation_of_a_green_suite():
    report = investigate(ROOT, VICTIM, ["benchmarks/masked"], budget=60, goal="all")
    assert report["verdict"] == "POLLUTER_CONFIRMED"
    found = report["polluters"][0]
    assert found["test"].endswith("::test_apply_coupon")
    assert "CART" in found["shared_state"][0]
    assert "test_apply_coupon" in as_markdown(report)


def test_command_line_reports_bad_input(tmp_path):
    done = subprocess.run(
        [sys.executable, "-m", "flint.network.live", "benchmarks/masked/test_checkout.py::nope",
         "--scope", "benchmarks/masked", "--output", str(tmp_path / "r.json")],
        cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 2
    assert "not collected" in done.stderr


def test_replay_isolates_memory_between_sequences(tmp_path):
    (tmp_path / "test_x.py").write_text(
        "S = []\ndef test_a():\n    S.append(1)\ndef test_b():\n    assert not S\n")
    from flint.network.live import PytestBackend
    a, b = "test_x.py::test_a", "test_x.py::test_b"
    rows = PytestBackend(tmp_path).batch([[b], [a, b], [b]], ["test_x.py"])[1:]
    assert [r["status"] for r in rows] == ["PASS", "FAIL", "PASS"]
    json.dumps(rows)


def test_a_confidently_wrong_model_does_not_end_the_search():
    class Blind:
        def predict(self, x):
            return np.tile([0.99998, 0.00001, 0.00001], (len(x), 1))

    class Suite:
        profiles = [None] * 31

        def rows(self, victim, candidates):
            return np.zeros((len(candidates), 1))

    for sweeps in (False, True):
        report, _ = simulate([0] * 17 + [1] + [0] * 12, model=Blind(), suite=Suite(), sweeps=sweeps)
        assert [p["test"] for p in report["polluters"]] == ["t::17"]


def repo(folder, **files):
    for name, text in files.items():
        (folder / name.replace("__", ".")).write_text(text)
    return folder


def test_project_configuration_is_honoured(tmp_path):
    repo(tmp_path, pytest__ini="[pytest]\npython_functions = check_*\n",
         test_s__py="S = []\ndef check_a():\n    S.append(1)\ndef check_v():\n    assert not S\n")
    report = investigate(tmp_path, "test_s.py::check_v", budget=60)
    assert report["polluters"][0]["test"] == "test_s.py::check_a"


@pytest.mark.parametrize("damage", ["time.sleep(60)", "os._exit(3)"])
def test_a_victim_that_never_finishes_is_not_called_clean(tmp_path, damage):
    repo(tmp_path, test_s__py=f"""import os, time
S = []
def test_a():
    S.append(1)
def test_v():
    if S:
        {damage}
""")
    report = investigate(tmp_path, "test_s.py::test_v", budget=30, timeout=2)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["victim_did_not_finish_after"] == ["test_s.py::test_a"]
    assert "test_a" in as_markdown(report)


def test_a_hanging_run_is_cut_off_at_the_budget(tmp_path):
    repo(tmp_path, test_s__py="""import time
S = []
def test_a():
    S.append(1)
def test_v():
    if S:
        time.sleep(60)
""")
    report = investigate(tmp_path, "test_s.py::test_v", budget=4, timeout=40)
    assert report["spent_seconds"] < 6


def test_files_left_on_disk_are_reported_as_such(tmp_path):
    repo(tmp_path, test_s__py="""from pathlib import Path
F = Path(__file__).with_name("state.txt")
def test_a():
    F.write_text("x")
def test_v():
    assert not F.exists()
""")
    assert investigate(tmp_path, "test_s.py::test_v", budget=30)["verdict"] == "STATE_LEFT_ON_DISK"


def test_skipped_victim(tmp_path):
    repo(tmp_path, test_s__py="import pytest\ndef test_a(): pass\n@pytest.mark.skip\ndef test_v(): pass\n")
    assert investigate(tmp_path, "test_s.py::test_v", budget=30)["verdict"] == "VICTIM_DID_NOT_FINISH"


@pytest.mark.parametrize("budget", [0, -1, float("nan"), float("inf")])
def test_impossible_budgets_are_refused(budget):
    with pytest.raises(ValueError, match="Budget"):
        investigate(ROOT, VICTIM, ["benchmarks/masked"], budget=budget)
