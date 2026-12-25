"""Controlled search fixture: lexical decoys plus a shared-state mutation."""
STATE = {"mode": "normal"}


def test_snapshot_default_labels():
    assert "mode" in STATE


def test_snapshot_default_fields():
    assert len(STATE) == 1


def test_snapshot_default_metadata():
    assert isinstance(STATE, dict)


def test_snapshot_defaults():
    assert STATE["mode"] == "normal"


def test_z_apply_overrides():
    STATE["mode"] = "strict"
    assert STATE["mode"] == "strict"
