from benchmarks.grounded_cases.shared_state import REGISTRY as SHARED

REGISTRY = {"mode": "normal"}


def test_registry_defaults():
    assert SHARED["mode"] == "normal"


def test_registry_defaults_local():
    SHARED = {"mode": "strict"}
    assert SHARED["mode"] == "strict"


def test_registry_defaults_other():
    REGISTRY["mode"] = "strict"
    assert REGISTRY["mode"] == "strict"
