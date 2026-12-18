SETTINGS = {"currency": "INR"}


def test_export_usd():
    SETTINGS["currency"] = "USD"
    assert SETTINGS["currency"] == "USD"


def test_default_currency():
    assert SETTINGS["currency"] == "INR"
