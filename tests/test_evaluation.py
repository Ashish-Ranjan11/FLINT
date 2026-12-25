import random
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import evaluate_masking as ev  # noqa: E402
from generate_suites import KINDS, RESERVED, Suite  # noqa: E402

RECORD = {"seconds": [1.0, 2.0, 3.0, 4.0, 0.5]}
VICTIM = {"victim": 4, "polluters": [1], "cleaners": [2]}


def trace(budget=1000):
    return ev.Trace(ev.World(RECORD, VICTIM, 1.0), budget)


def test_costs_add_up():
    t = trace()
    ev.one_by_one(t, [0, 1])
    # [0,v] and [1,v], then the confirmation: [1,v] again and v alone.
    assert t.found == [((1 + 1 + .5) + (1 + 2 + .5) * 2 + (1 + .5), 1)]


def test_one_process_pays_for_one_start_and_one_victim_per_pair():
    t = trace()
    ev.pairs_in_one_process(t, [0, 1, 2, 3])
    confirm = (1 + 2 + .5) + (1 + .5)
    assert t.found == [(1 + 1 + 2 + 2 * .5 + confirm, 1)]
    assert t.world.spent == pytest.approx(t.found[0][0] + 1 + 3 + 4 + 2 * .5)


def test_splitting_is_fooled_by_a_cleaner_and_the_fallback_is_not():
    fooled, careful = trace(), trace()
    ev.splitting(fooled, [0, 1, 2, 3])
    ev.splitting_then_singles(careful, [0, 1, 2, 3])
    assert fooled.found == []
    assert [t for _, t in careful.found] == [1]


def test_nothing_runs_past_the_budget():
    t = trace(5)
    with pytest.raises(StopIteration):
        ev.one_by_one(t, [3, 2, 1, 0])
    assert t.world.spent <= 5


def test_bootstrap_resamples_whole_suites():
    low, high = ev.bootstrap([0.0] * 9 + [1.0], ["a"] * 9 + ["b"], np.random.default_rng(0))
    assert (low, high) == (0.0, 1.0)


@pytest.mark.parametrize("kind", KINDS + RESERVED)
def test_generated_suites_are_valid_and_repeatable(kind):
    a, b = (Suite(kind, random.Random(3)).build(40) for _ in range(2))
    assert a == b
    compile(a[0], kind, "exec")
