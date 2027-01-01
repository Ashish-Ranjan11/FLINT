import ast
import os
import subprocess
import textwrap

import pytest

from flint.fixes import add_to_source, narrow_scope, patch
from flint.network.agents import as_markdown
from flint.network.live import investigate


def project(folder, **files):
    for name, text in files.items():
        (folder / f"{name}.py").write_text(textwrap.dedent(text))
    return folder


def fix(folder, victim="test_s.py::test_v", **options):
    before = {p: p.read_bytes() for p in folder.glob("*.py")}
    report = investigate(folder, victim, budget=60, fix=True, **options)
    assert {p: p.read_bytes() for p in folder.glob("*.py")} == before  # checkout untouched
    assert as_markdown(report)
    return report["fix"]


def applies(folder, patch_text):
    subprocess.run(["git", "init", "-q"], cwd=folder, check=True)
    subprocess.run(["git", "apply", "-"], input=patch_text.encode(), cwd=folder, check=True)
    done = subprocess.run(["python3", "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=folder,
                          capture_output=True, text=True)
    return done.returncode == 0


@pytest.mark.parametrize("setup, damage, check, cause", [
    ("CACHE = {}", "app.CACHE['k'] = 1", "assert not app.CACHE", "app.CACHE"),
    ("SEEN = []", "app.SEEN.append(1)", "assert app.SEEN == []", "app.SEEN"),
    ("IDS = {1}", "app.IDS.add(2)", "assert app.IDS == {1}", "app.IDS"),
    ("MODE = 'a'", "app.MODE = 'b'", "assert app.MODE == 'a'", "app.MODE"),
    ("class S:\n    x = None", "app.S.x = 3", "assert app.S.x is None", "app.S.x"),
    ("class S:\n    pass", "app.S.x = 3", "assert not hasattr(app.S, 'x')", "app.S.x"),
    ("class C:\n    pass\nc = C()\nc.x = 1", "app.c.x = 2", "assert app.c.x == 1", "app.c.x"),
    ("def f(a=[]):\n    a.append(1)\n    return len(a)", "app.f()", "assert app.f() == 1",
     "app.f.__defaults__[0]"),
    ("import functools\nN = [1]\n@functools.lru_cache(None)\ndef f():\n    return N[0]",
     "app.N[0] = 5; app.f(); app.N[0] = 1", "assert app.f() == 1", "app.f"),
    ("import os", "import os; os.environ['FLINT_T'] = '1'",
     "import os; assert 'FLINT_T' not in os.environ", "os.environ"),
    ("def f():\n    return 1", "app.f = lambda: 2", "assert app.f() == 1", "app.f"),
])
def test_restores_many_kinds_of_state(tmp_path, setup, damage, check, cause):
    project(tmp_path, app=setup)
    (tmp_path / "test_s.py").write_text(
        f"import app\n\n\ndef test_a():\n    {damage}\n\n\ndef test_v():\n    {check}\n")
    result = fix(tmp_path)
    assert result["status"] == "VERIFIED", result
    assert result["state"] == [cause]
    assert result["suite_checked"]
    assert applies(tmp_path, result["patch"])


def test_class_level_damage_gets_a_class_fixture(tmp_path):
    project(tmp_path, app="MODE = 'a'\n", test_s="""
        import unittest
        import app


        class TestA(unittest.TestCase):
            @classmethod
            def setUpClass(cls):
                app.MODE = 'b'

            def test_a(self):
                pass


        def test_v():
            assert app.MODE == 'a'
        """)
    result = fix(tmp_path)
    assert result["status"] == "VERIFIED"
    assert 'scope="class"' in result["fixture"]
    assert applies(tmp_path, result["patch"])


def test_shared_fixture_is_narrowed(tmp_path):
    project(tmp_path, conftest="""
        import pytest


        @pytest.fixture(scope="session")
        def box():
            return []
        """, test_s="""
        def test_a(box):
            box.append(1)


        def test_v(box):
            assert box == []
        """)
    result = fix(tmp_path)
    assert (result["status"], result["kind"], result["file"]) == ("VERIFIED", "narrow", "conftest.py")
    assert result["state"] == ["fixture box"]
    assert applies(tmp_path, result["patch"])


def test_state_of_a_module_imported_by_the_polluter(tmp_path):
    project(tmp_path, lazy="VALUE = [0]\n", test_s="""
        def test_a():
            import lazy
            lazy.VALUE[0] = 1


        def test_v():
            import lazy
            assert lazy.VALUE[0] == 0
        """)
    assert fix(tmp_path)["state"] == ["lazy.VALUE"]


def test_fix_that_breaks_another_test_is_refused(tmp_path):
    project(tmp_path, app="S = []\n", test_s="""
        import app


        def test_a():
            app.S.append(1)


        def test_b():
            assert app.S == [1]


        def test_v():
            assert app.S == []
        """)
    result = fix(tmp_path)
    assert result["status"] == "CAUSE_ONLY"
    assert result["state"] == ["app.S"]
    assert "test_b" in result["reason"]


def test_state_out_of_reach_is_admitted(tmp_path):
    project(tmp_path, app="class Base:\n    pass\n", test_s="""
        import app
        import sys


        def test_a():
            class Child(app.Base):
                pass
            sys.setrecursionlimit(1234)


        def test_v():
            assert sys.getrecursionlimit() != 1234
        """)
    result = fix(tmp_path)
    assert result["status"] == "NOT_FOUND"
    assert "patch" not in result


def test_pytest_import_goes_after_docstring_and_future():
    out = add_to_source('"""Doc."""\nfrom __future__ import annotations\nimport os\n', "X = 1\n")
    assert out.splitlines()[:4] == ['"""Doc."""', "from __future__ import annotations",
                                    "import pytest", "import os"]
    ast.parse(out)
    assert add_to_source("import pytest\n", "X = 1\n").count("import pytest") == 1


def test_line_endings_and_missing_final_newline():
    out = add_to_source("import pytest\r\nA = 1", "def f():\n    pass\n")
    assert "\n" not in out.replace("\r\n", "")
    text = patch("t.py", "import pytest\nA = 1", "import pytest\nA = 1\nB = 2\n")
    assert "\\ No newline at end of file" in text


@pytest.mark.parametrize("line, expected", [
    ("@pytest.fixture(scope='session')", '@pytest.fixture(scope="function")'),
    ("@pytest.fixture(name='box', scope=\"module\")", "@pytest.fixture(name='box', scope=\"function\")"),
    ("@pytest.fixture", None),
])
def test_narrow_scope(line, expected):
    out = narrow_scope(f"import pytest\n{line}\ndef box():\n    return []\n", "box")
    assert out is None if expected is None else expected in out


APP = "S = []\n"
POLLUTE = "import app\n\n\ndef test_a():\n    app.S.append(1)\n"
CHECK = "import app\n\n\ndef test_v():\n    assert app.S == []\n"


@pytest.mark.parametrize("absolute", [True, False])
def test_linked_files_are_never_written(tmp_path, absolute):
    outside, root = tmp_path / "outside", tmp_path / "repo"
    outside.mkdir()
    root.mkdir()
    (outside / "real.py").write_text(POLLUTE)
    project(root, app=APP, test_v=CHECK)
    os.symlink(outside / "real.py" if absolute else "../outside/real.py", root / "test_a.py")
    report = investigate(root, "test_v.py::test_v", budget=60, fix=True)
    assert report["fix"]["status"] == "CAUSE_ONLY"
    assert (outside / "real.py").read_text() == POLLUTE


def test_crash_elsewhere_is_a_refusal(tmp_path):
    project(tmp_path, app=APP, test_a=POLLUTE, test_v=CHECK, test_z="""
        import os
        import app


        def test_z():
            if not app.S:
                os.kill(os.getpid(), 9)
        """)
    result = fix(tmp_path, "test_v.py::test_v")
    assert result["status"] == "CAUSE_ONLY"
    assert "crash" in result["reason"]


def test_new_teardown_error_is_a_refusal(tmp_path):
    project(tmp_path, app=APP, test_a=POLLUTE, test_v=CHECK, test_b="""
        import app
        import pytest


        @pytest.fixture
        def strict():
            yield
            assert app.S


        def test_b(strict):
            pass
        """)
    assert fix(tmp_path, "test_v.py::test_v")["status"] == "CAUSE_ONLY"


def test_existing_fixture_names_are_kept(tmp_path):
    project(tmp_path, app=APP, test_v=CHECK,
            test_a="import pytest\n" + POLLUTE + "\n\n@pytest.fixture\ndef restore_s():\n    return 1\n")
    result = fix(tmp_path, "test_v.py::test_v")
    assert "def restore_s_2():" in result["fixture"]
    assert applies(tmp_path, result["patch"])


def test_form_feed_does_not_corrupt_the_patch(tmp_path):
    project(tmp_path, app=APP, test_v=CHECK)
    (tmp_path / "test_a.py").write_text("import app\n\x0c\n" + POLLUTE)
    assert applies(tmp_path, fix(tmp_path, "test_v.py::test_v")["patch"])


def test_second_polluter_is_reported(tmp_path):
    project(tmp_path, app=APP, test_a=POLLUTE, test_b=POLLUTE.replace("test_a", "test_b"), test_v=CHECK)
    result = fix(tmp_path, "test_v.py::test_v", goal="all")
    assert result["status"] == "VERIFIED"
    assert len(result["still_failing_after"]) == 1


def test_fixture_must_work_when_its_file_runs_alone(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    project(tmp_path / "b", helper_b="S = []\n", test_v="import helper_b\ndef test_v():\n    assert not helper_b.S\n")
    project(tmp_path / "a", test_a="import sys\ndef test_a():\n    m = sys.modules.get('helper_b')\n"
                                   "    if m:\n        m.S.append(1)\n")
    assert fix(tmp_path, "b/test_v.py::test_v")["status"] == "CAUSE_ONLY"


def test_unusual_encoding_is_explained(tmp_path):
    project(tmp_path, app=APP, test_v=CHECK)
    (tmp_path / "test_a.py").write_bytes(b"# -*- coding: latin-1 -*-\n# \xe9\n" + POLLUTE.encode())
    result = fix(tmp_path, "test_v.py::test_v")
    assert result["status"] == "CAUSE_ONLY"
    assert "UTF-8" in result["reason"]


def test_class_descriptor_is_saved_raw(tmp_path):
    project(tmp_path, app="""
        class D:
            def __init__(self, v):
                self.v = v

            def __get__(self, obj, cls):
                return self.v


        class K:
            f = D(1)
        """, test_s="""
        import app


        def test_a():
            app.K.f = 2


        def test_v():
            assert app.K.f == 1
        """)
    result = fix(tmp_path)
    assert "vars(target)['f']" in result["fixture"]
    assert applies(tmp_path, result["patch"])
