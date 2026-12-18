import unittest

from flint.agent import EXPERIMENTS, execute_pytest
from flint.robust import (
    KNOWN,
    UNKNOWN,
    initial_posterior,
    class_posterior,
    posterior_update,
    investigate_robust,
)


def executor(pattern):
    def execute(experiment):
        failed = pattern[EXPERIMENTS.index(experiment)]
        return {"status": "FAIL" if failed else "PASS"}
    return execute


class TestRobustPlanner(unittest.TestCase):
    def test_prior_normalization_and_open_set_mass(self):
        posterior = initial_posterior()
        self.assertEqual(len(UNKNOWN), 11)
        self.assertAlmostEqual(sum(posterior.values()), 1.0)
        self.assertAlmostEqual(class_posterior(posterior)["out_of_model"], 1 / 6)

    def test_bayesian_update_normalizes(self):
        posterior = posterior_update(initial_posterior(), EXPERIMENTS[0], True)
        self.assertAlmostEqual(sum(posterior.values()), 1.0)

    def test_clean_structured_cases(self):
        for label, pattern in KNOWN.items():
            with self.subTest(case=label):
                report = investigate_robust(executor(pattern), budget=24)
                self.assertEqual(report["diagnosis"], label)
                self.assertEqual(report["contexts_observed"], 4)
                self.assertLessEqual(report["spent"], 24)

    def test_clean_held_out_patterns(self):
        for pattern in ((0, 1, 1, 1), (0, 1, 1, 0)):
            with self.subTest(pattern=pattern):
                report = investigate_robust(executor(pattern), budget=24)
                self.assertEqual(report["diagnosis"], "INCONCLUSIVE")
                self.assertEqual(report["reason"], "OUT_OF_MODEL_SUPPORTED")

    def test_low_budget_and_errors_abstain(self):
        low = investigate_robust(executor(KNOWN["interaction"]), budget=2)
        errors = investigate_robust(lambda _: {"status": "ERROR"}, budget=6)
        for report, budget in ((low, 2), (errors, 6)):
            self.assertEqual(report["diagnosis"], "INCONCLUSIVE")
            self.assertLessEqual(report["spent"], budget)
        self.assertEqual(errors["contexts_observed"], 0)

    def test_live_interaction(self):
        report = investigate_robust(
            lambda e: execute_pytest("interaction", e), budget=24
        )
        self.assertEqual(report["diagnosis"], "interaction")
        self.assertLessEqual(report["spent"], 24)
