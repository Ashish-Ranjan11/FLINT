import os

STATE = {"dirty": False}


def test_polluter():
    STATE["dirty"] = True


def test_victim():
    case = os.environ.get("FLINT_BENCH_CASE", "stable")
    strict = os.environ.get("FLINT_STRICT") == "1"
    dirty = STATE["dirty"]

    failures = {
        "stable": False,
        "order": dirty,
        "environment": strict,
        "interaction": dirty and strict,
        "persistent": True,
    }

    assert not failures[case], "Controlled benchmark failure"
