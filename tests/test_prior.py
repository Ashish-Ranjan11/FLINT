import json

import numpy as np
import pytest

pytest.importorskip("xgboost")
pytest.importorskip("sklearn")

from flint.features import NAMES  # noqa: E402
from flint.network.live import DEFAULT_MODEL, load_model  # noqa: E402
from flint.prior import RolePrior  # noqa: E402


@pytest.fixture(scope="module")
def trained():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(900, len(NAMES)))
    y = np.where(x[:, 0] > 1.2, 1, np.where(x[:, 1] > 1.2, 2, 0))
    return RolePrior().fit(x, y, np.repeat(np.arange(30), 30)), x, y


def test_probabilities_are_valid_and_informative(trained):
    prior, x, y = trained
    p = prior.predict(x)
    assert np.allclose(p.sum(1), 1)
    assert p[y == 1, 1].mean() > 5 * p[y == 0, 1].mean()


def test_saved_prior_gives_the_same_answers(trained, tmp_path):
    prior, x, _ = trained
    prior.save(tmp_path)
    assert np.allclose(RolePrior.load(tmp_path).predict(x[:50]), prior.predict(x[:50]), atol=1e-5)


def test_other_feature_sets_are_refused(trained, tmp_path):
    trained[0].save(tmp_path)
    path = tmp_path / "calibration.json"
    meta = json.loads(path.read_text())
    meta["features"][0] = "something_else"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="different features"):
        RolePrior.load(tmp_path)


def test_missing_custom_model_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path)


def test_shipped_model_loads():
    assert (DEFAULT_MODEL / "roles.json").exists()
    p = load_model().predict(np.zeros((2, len(NAMES))))
    assert p.shape == (2, 3)
