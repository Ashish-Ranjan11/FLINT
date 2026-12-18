import pytest

from flint.agent import (
    EXPERIMENTS,
    HYPOTHESES,
    investigate,
    execute_pytest,
    information_gain,
)


@pytest.mark.parametrize("case", HYPOTHESES[:-1])
def test_live_diagnosis(case):

    report = investigate(
        lambda e: execute_pytest(case, e),
        budget=16,
    )

    assert report["diagnosis"] == case
    assert report["spent"] <= 16


def test_budget_limit():
    report = investigate(
        lambda e: {"status": "PASS"},
        budget=2,
    )

    assert report["spent"] <= 2


def test_executor_errors_are_inconclusive():
    report = investigate(
        lambda e: {"status": "ERROR"},
        budget=5,
    )

    assert report["diagnosis"] == "INCONCLUSIVE"


def test_information_gain_is_nonnegative():
    beliefs = {
        h: 1 / len(HYPOTHESES)
        for h in HYPOTHESES
    }

    for experiment in EXPERIMENTS:
        assert information_gain(
            beliefs, experiment
        ) >= -1e-10
