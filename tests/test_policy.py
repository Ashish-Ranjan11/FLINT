from flint.agent import investigate, EXPERIMENTS


def test_fixed_policy_covers_all_experiments():

    visited = []

    def execute(experiment):
        visited.append(experiment)
        return {"status": "ERROR"}

    report = investigate(
        execute,
        budget=6,
        policy="fixed",
    )

    assert tuple(visited) == EXPERIMENTS
    assert report["spent"] == 6
    assert report["diagnosis"] == "INCONCLUSIVE"
