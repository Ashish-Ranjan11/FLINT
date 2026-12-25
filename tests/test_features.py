import numpy as np
import pytest

from flint.access import Analyzer, overlap
from flint.features import NAMES, SuiteFeatures

HEADER = '''
import helpers

class Service:
    mode = 0
    other = 0

class Child(Service):
    pass

def lookup():
    return lookup.value
lookup.value = 0

def dirty():
    Service.mode = 3

def set_it(value):
    setattr(Service, "mode", value)

'''


def shared(tmp_path, writer, reader, header=HEADER):
    def body(text):
        return "".join(f"    {line}\n" for line in text.splitlines())
    (tmp_path / "test_x.py").write_text(
        header + "def test_w():\n" + body(writer) + "\ndef test_r():\n" + body(reader))
    analyzer = Analyzer(tmp_path)
    w, r = (analyzer.profile(f"test_x.py::{n}") for n in ("test_w", "test_r"))
    return max((overlap(a, b) for a in w.writes for b in r.reads), default=0)


@pytest.mark.parametrize("writer, reader", [
    ("Service.mode = 1", "assert Service.mode == 0"),
    ("dirty()", "assert Service.mode == 0"),
    ("set_it(4)", "assert getattr(Service, 'mode') == 0"),
    ("setattr(Service, 'mode', 1)", "assert Service.mode == 0"),
    ("del Service.mode", "assert Service.mode == 0"),
    ("delattr(Service, 'mode')", "assert getattr(Service, 'mode', 0) == 0"),
    ("Service.mode += 1", "assert Service.mode == 0"),
    ("lookup.value = 2", "assert lookup() == 0"),
])
def test_exact_matches(tmp_path, writer, reader):
    assert shared(tmp_path, writer, reader) == 2


@pytest.mark.parametrize("writer, reader", [
    ("Service.other = 1", "assert Service.mode == 0"),
    ("Service = type('S', (), {})\nService.mode = 1", "assert Service.mode == 0"),
    ("setattr(Service, 'other', 1)", "assert Service.mode == 0"),
    ("setattr = print\nsetattr(Service, 'mode', 1)", "assert Service.mode == 0"),
    ("assert Service.mode == 0", "assert Service.mode == 0"),
])
def test_unrelated_or_shadowed_state_does_not_match(tmp_path, writer, reader):
    assert shared(tmp_path, writer, reader) == 0


def test_dynamic_names_are_not_guessed(tmp_path):
    assert shared(tmp_path, "name = 'mode'\nsetattr(Service, name, 1)",
                  "assert Service.mode == 0") == 0


def test_rows_match_the_feature_names(tmp_path):
    (tmp_path / "test_x.py").write_text(HEADER + "def test_a():\n    dirty()\ndef test_b():\n    pass\n")
    suite = SuiteFeatures(Analyzer(tmp_path), ["test_x.py::test_a", "test_x.py::test_b"], [0.1, 0.1])
    rows = suite.rows(1, [0])
    assert rows.shape == (1, len(NAMES))
    assert np.isfinite(rows).all()


def test_unreadable_source_still_gives_a_row(tmp_path):
    (tmp_path / "test_x.py").write_text("def test_a(:\n")
    suite = SuiteFeatures(Analyzer(tmp_path), ["test_x.py::test_a", "test_x.py::test_b"], [0.1, 0.1])
    assert np.isfinite(suite.rows(1, [0])).all()
