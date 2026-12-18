import pytest

from flint.replay import diagnose


A = "benchmarks/test_currency.py::test_export_usd"
B = "benchmarks/test_currency.py::test_default_currency"


def test_order_dependent_failure():
    report = diagnose(A, B)

    assert report["classification"] == "ORDER_DEPENDENCE_CANDIDATE"
    assert report["suspected_sequence"] == [A, B]
    assert report["runs"]["isolated_a"]["status"] == "PASS"
    assert report["runs"]["isolated_b"]["status"] == "PASS"
    assert report["runs"]["forward"]["status"] == "FAIL"
    assert report["runs"]["reverse"]["status"] == "PASS"


def test_reverse_order_detection():
    report = diagnose(B, A)

    assert report["suspected_sequence"] == [A, B]


def test_duplicate_nodes_rejected():
    with pytest.raises(ValueError):
        diagnose(A, A)
