import benchmarks.grounded_cases.shared_state as common


def test_z_registry_override():
    common.REGISTRY["mode"] = "strict"
    assert common.REGISTRY["mode"] == "strict"
