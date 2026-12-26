import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("sklearn")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from collect_roles import SENTINEL_EVERY, poetry_dependencies, with_sentinels  # noqa: E402
from evaluate_real import load_real, per_project  # noqa: E402


def test_poetry_versions_become_plain_requirements(tmp_path):
    (tmp_path / "pyproject.toml").write_text("""
[tool.poetry.dependencies]
python = "^3.8"
six = "^1.12"
attrs = "*"
early = "^0.4.1"
pinned = "2.0"
extra = {version = ">=3", optional = true}
local = {path = "../x"}
""")
    assert poetry_dependencies(tmp_path) == [
        "six>=1.12,<2", "attrs", "early>=0.4.1,<0.5", "pinned==2.0", "extra>=3"]


def test_missing_project_file_means_no_requirements(tmp_path):
    assert poetry_dependencies(tmp_path) == []


def test_victim_is_rechecked_throughout():
    jobs = with_sentinels([("pair", [str(i), "v"]) for i in range(SENTINEL_EVERY + 1)], "v")
    assert [i for i, (tag, _) in enumerate(jobs) if tag == "sentinel"] == [
        0, SENTINEL_EVERY + 1, SENTINEL_EVERY + 3]


def test_measured_roles_are_loaded(tmp_path):
    repo = tmp_path / "work/p/repo"
    repo.mkdir(parents=True)
    (repo / "test_x.py").write_text(
        "S = []\ndef test_a():\n    S.append(1)\ndef test_b():\n    S.clear()\ndef test_v():\n    assert not S\n")
    a, b, v = (f"test_x.py::test_{n}" for n in "abv")
    (tmp_path / "roles").mkdir()
    (tmp_path / "roles/p.json").write_text(json.dumps({
        "project": "p", "tests": [a, b, v], "seconds": [0.1] * 3, "victims": [
            {"victim": v, "issue": None, "polluters": [a], "cleaners": {a: [b]},
             "groups": [{"order": [0, 1], "status": "PASS"}, {"order": [1, 0], "status": "FAIL"}]},
            {"victim": b, "issue": "drift"}]}))
    (tmp_path / "roles/q.json").write_text(json.dumps({"project": "q", "error": "clone"}))
    data, projects, issues, agree = load_real(tmp_path / "roles", tmp_path / "work")
    assert len(data) == 1 and list(data[0]["y"]) == [1, 2]
    assert projects == {"listed": 2, "usable": 1, "could not collect": 1}
    assert issues == {"usable": 1, "drift": 1}
    assert agree["runs"] == agree["match"] == 2


def test_projects_count_equally():
    rows = [{"project": "big", "first": 0.0}] * 9 + [{"project": "small", "first": 1.0}]
    assert per_project(rows, "first").mean() == 0.5
