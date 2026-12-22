import ast
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from flint.discovery import discover, rank_candidates
from flint.grounded import Resource, grounded_rank, grounded_proposal, overlap


ROOT = Path(__file__).resolve().parents[1]


def rank(path, target, extra=()):
    files = [path, *extra]
    nodes = [
        file + "::" + item.name
        for file in files
        for item in ast.parse((ROOT / file).read_bytes()).body
        if isinstance(item, ast.FunctionDef) and item.name.startswith("test_")
    ]
    return grounded_rank(ROOT, target, rank_candidates(target, nodes))


class TestGroundedRanking(unittest.TestCase):
    def setUp(self):
        self.path = "benchmarks/test_llm_triage.py"
        self.target = self.path + "::test_snapshot_defaults"
        self.expected = self.path + "::test_z_apply_overrides"
        self.ranked = rank(self.path, self.target)

    def test_rank_actual_stage7_mutation(self):
        self.assertEqual(self.ranked[0]["nodeid"], self.expected)
        self.assertEqual(self.ranked[0]["evidence_tier"], 2)
        self.assertTrue(self.ranked[0]["evidence"][0]["write_lines"])

    def test_disjoint_keys_and_local_shadow(self):
        path = "benchmarks/grounded_cases/test_key_identity.py"
        rows = rank(path, path + "::test_cache_default")
        self.assertEqual(rows[0]["nodeid"], path + "::test_z_helper")
        self.assertEqual(rows[0]["helpers"], ["_poison"])
        self.assertEqual([r["evidence_tier"] for r in rows], [2, 0, 0])

    def test_import_alias_and_module_identity(self):
        base = "benchmarks/grounded_cases/"
        path = base + "test_shared_target.py"
        other = base + "test_shared_mutation.py"
        rows = rank(path, path + "::test_registry_defaults", [other])
        self.assertEqual(rows[0]["nodeid"], other + "::test_z_registry_override")
        self.assertEqual([r["evidence_tier"] for r in rows], [2, 0, 0])

    def test_resource_overlap(self):
        a = Resource("a", "CACHE")
        self.assertEqual(overlap(a, a.child("key#one")), 1)
        self.assertEqual(overlap(a.child("*"), a.child("key#one")), 1)
        self.assertEqual(overlap(a.child("key#two"), a.child("key#one")), 0)
        self.assertEqual(overlap(a, Resource("b", "CACHE")), 0)

    def test_uninspected_rank_rejected(self):
        result, audit = grounded_proposal(
            self.ranked, lambda _: '{"tool":"rank","ids":["C002"]}'
        )
        self.assertEqual(audit["status"], "UNINSPECTED_RANK_REJECTED")
        self.assertEqual(result, self.ranked)

    def test_inspected_bad_proposal_cannot_cross_tier(self):
        answers = iter([
            '{"tool":"inspect","ids":["C002"]}',
            '{"tool":"rank","ids":["C002"]}',
        ])
        result, audit = grounded_proposal(self.ranked, lambda _: next(answers))
        self.assertEqual(audit["status"], "MODEL_PROPOSAL_ACCEPTED")
        self.assertEqual(result[0]["nodeid"], self.expected)
        self.assertGreater(result[1]["model_preference"], 0)

    def test_invalid_alias_fallback(self):
        result, audit = grounded_proposal(
            self.ranked, lambda _: '{"tool":"inspect","ids":["C999"]}'
        )
        self.assertEqual(audit["status"], "MODEL_FALLBACK")
        self.assertEqual(result, self.ranked)

    def test_evidence_is_not_a_diagnosis(self):
        report = discover(lambda _: {"status": "PASS"}, self.target, self.ranked, budget=14)
        self.assertEqual(report["diagnosis"], "INCONCLUSIVE")
        self.assertIsNone(report["candidate"])
        self.assertLessEqual(report["spent"], 14)

    def test_matched_experiments_confirm_with_budget(self):
        def execute(nodes):
            return {"status": "FAIL" if nodes == [self.expected, self.target] else "PASS"}
        report = discover(execute, self.target, self.ranked, budget=14)
        self.assertEqual(report["candidate"], self.expected)
        self.assertEqual(report["spent"], 11)

    def test_dynamic_key_is_broad_evidence(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test_dynamic.py"
            path.write_text(
                'CACHE = {}\ndef test_a():\n    assert CACHE["key"] == 1\n'
                'def test_b(key):\n    CACHE[key] = 1\n',
                encoding="utf-8",
            )
            a, b = "test_dynamic.py::test_a", "test_dynamic.py::test_b"
            rows = grounded_rank(tmp, a, rank_candidates(a, [a, b]))
            self.assertEqual(rows[0]["evidence_tier"], 1)


if __name__ == "__main__":
    unittest.main()
