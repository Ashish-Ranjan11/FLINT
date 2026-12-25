"""A passing suite with a hidden polluter: test_reset_cart undoes the damage."""
CART = {"discount": 0, "currency": "INR"}


def _give_discount(value):
    CART["discount"] = value


def test_apply_coupon():
    _give_discount(15)
    assert CART["discount"] == 15


def test_change_currency():
    CART["currency"] = "USD"
    assert CART["currency"] == "USD"


def test_reset_cart():
    CART.update(discount=0, currency="INR")
    assert CART["discount"] == 0


def test_totals_add_up():
    assert sum([120, 80]) == 200


def test_full_price():
    assert CART["discount"] == 0
