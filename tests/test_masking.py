import itertools

import numpy as np
import pytest

from flint.masking import (
    CLEANER, NEUTRAL, POLLUTER, Beliefs, best_order, choose_run, failure_probability, outcome,
)


def worlds(prior):
    n = len(prior)
    return {r: np.prod([prior[i, r[i]] for i in range(n)])
            for r in itertools.product(range(3), repeat=n)}


def exact(weights, n):
    total = sum(weights.values())
    return np.array([[sum(w for r, w in weights.items() if r[i] == k) / total
                      for k in range(3)] for i in range(n)])


@pytest.mark.parametrize("seed", range(25))
def test_first_update_matches_enumeration(seed):
    rng = np.random.default_rng(seed)
    prior = rng.dirichlet([4, 1, 1], 5)
    group = rng.permutation(5)[:rng.integers(1, 6)]
    failed = bool(rng.random() < 0.5)
    weights = worlds(prior)
    fail_mass = sum(w for r, w in weights.items() if outcome(r, group))
    assert failure_probability(prior, group) == pytest.approx(fail_mass)
    beliefs = Beliefs(prior, noise=0.01)
    beliefs.observe(group, failed)
    for r in weights:
        weights[r] *= 0.99 if outcome(r, group) == failed else 0.01
    assert np.allclose(beliefs.marginals, exact(weights, 5), atol=1e-6)


@pytest.mark.parametrize("seed", range(25))
def test_order_is_optimal(seed):
    prior = np.random.default_rng(seed).dirichlet([3, 1, 1], 5)
    best = max(failure_probability(prior, list(o)) for o in itertools.permutations(range(5)))
    assert failure_probability(prior, best_order(prior, range(5))) == pytest.approx(best)


def test_repeated_updates_stay_close_to_exact():
    errors = []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        prior = rng.dirichlet([6, 1, 1], 6)
        truth = [rng.choice(3, p=p) for p in prior]
        beliefs, weights = Beliefs(prior), worlds(prior)
        for _ in range(4):
            group = rng.permutation(6)[:rng.integers(1, 6)]
            failed = outcome(truth, group)
            beliefs.observe(group, failed)
            for r in weights:
                weights[r] *= 0.99 if outcome(r, group) == failed else 0.01
        errors.append(np.abs(beliefs.marginals - exact(weights, 6)).mean())
    assert np.mean(errors) < 0.05


def test_passing_group_does_not_clear_a_masked_polluter():
    prior = np.array([[0.5, 0.45, 0.05], [0.1, 0.05, 0.85]])
    beliefs = Beliefs(prior)
    beliefs.observe([0, 1], False)  # the likely cleaner runs last
    assert beliefs.marginals[0, POLLUTER] > 0.35
    alone = Beliefs(prior)
    alone.observe([0], False)
    assert alone.marginals[0, POLLUTER] < 0.02


def test_elimination_points_at_the_other_half():
    beliefs = Beliefs(np.tile([0.9, 0.08, 0.02], (8, 1)))
    beliefs.observe(range(8), True)
    before = beliefs.marginals[4:, POLLUTER].sum()
    beliefs.observe(range(4), False)
    assert beliefs.marginals[4:, POLLUTER].sum() > before


def test_planner_respects_budget_and_price():
    beliefs = Beliefs(np.tile([0.9, 0.05, 0.05], (6, 1)))
    seconds = np.array([0.1, 0.1, 0.1, 50, 50, 50])
    kind, run = choose_run(beliefs, seconds, range(6), 1.0, 0.1, 5.0)
    assert kind == "group"
    assert set(run) <= {0, 1, 2}
    assert choose_run(beliefs, seconds, range(6), 1.0, 0.1, 0.5) is None


def test_outcome_follows_the_last_writer():
    roles = [POLLUTER, CLEANER, NEUTRAL]
    assert outcome(roles, [1, 0, 2])
    assert not outcome(roles, [0, 1, 2])
    assert not outcome(roles, [])


@pytest.mark.parametrize("seed", range(10))
def test_premise_matches_enumeration(seed):
    prior = np.random.default_rng(seed).dirichlet([8, 1, 1], 5)
    weights = {r: w * (0.95 if POLLUTER in r else 0.05) for r, w in worlds(prior).items()}
    assert np.allclose(Beliefs(prior, premise=0.95).marginals, exact(weights, 5), atol=1e-6)


def test_premise_ends_once_a_polluter_is_settled():
    prior = np.tile([0.9, 0.05, 0.05], (6, 1))
    beliefs = Beliefs(prior, premise=0.95)
    assert beliefs.marginals[1, POLLUTER] > 0.1
    beliefs.settle(0, POLLUTER)
    assert beliefs.marginals[1, POLLUTER] == pytest.approx(0.05, abs=0.001)


def test_sweeps_for_quick_victims_and_groups_for_slow_ones():
    seconds = np.full(20, 0.1)
    beliefs = Beliefs(np.tile([0.94, 0.05, 0.01], (20, 1)))
    assert choose_run(beliefs, seconds, range(20), 2.0, 0.05, 500, sweeps=True)[0] == "sweep"
    assert choose_run(beliefs, seconds, range(20), 0.1, 20.0, 500, sweeps=True)[0] == "group"


def test_sweep_never_plans_past_the_budget():
    beliefs = Beliefs(np.tile([0.9, 0.05, 0.05], (50, 1)))
    kind, order = choose_run(beliefs, np.full(50, 1.0), range(50), 1.0, 0.1, 8.0, sweeps=True)
    assert 1.0 + len(order) * 1.1 <= 8.0


def test_sweep_evidence_matches_single_runs():
    prior = np.random.default_rng(3).dirichlet([6, 1, 1], 8)
    a, b = Beliefs(prior, premise=0.95), Beliefs(prior, premise=0.95)
    a.observe_sweep([0, 1, 2], 3)
    for i in range(3):
        b.observe([i], False)
    b.observe([3], True)
    assert np.allclose(a.marginals, b.marginals, atol=1e-3)
