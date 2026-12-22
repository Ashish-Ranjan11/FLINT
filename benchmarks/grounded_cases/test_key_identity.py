"""Controlled key identity and helper-call fixture."""
CACHE = {"used": 0, "other": 0}


def test_cache_default_metadata():
    CACHE["other"] = 1
    assert CACHE["other"] == 1


def test_cache_default_local():
    CACHE = {"used": 1}
    assert CACHE["used"] == 1


def test_cache_default():
    assert CACHE["used"] == 0


def _poison():
    CACHE["used"] = 1


def test_z_helper():
    _poison()
    assert CACHE["used"] == 1
