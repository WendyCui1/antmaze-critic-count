import itertools

import numpy as np
import pytest

from algorithms.transitive import create
from scripts.diagnose_dcrl_rankings import load_online_critic, ranking_table, sample_actions, score_actions
from test_transitive import Trajectories


def test_rankings_count_every_transition_and_preserve_five_head_marginals():
    before, after = np.array(list(itertools.product([-1, 0, 1], repeat=2))).T
    # Different heads can be the limiting critic for the two actions.
    data = np.stack([4 + before, 8 + before, 2 + after, 9 + after, 7 + after])
    perturbed = np.tile([[8], [4], [8], [2], [9]], (1, 9))
    pairs = ranking_table(data, perturbed, 1e-6)
    assert len(pairs) == 10
    assert {(p["head_a"], p["head_b"]) for p in pairs} == set(itertools.combinations(range(1, 6), 2))
    states = ("perturbed", "tie", "data")
    for row in pairs:
        for end in states:
            assert sum(row[f"{start}_to_{end}"] for start in states) == 3
        assert row["data_drop"] >= 0 and row["perturbed_drop"] >= 0
    assert all(pairs[0][f"{start}_to_{end}"] == 1 for start in states for end in states)
    np.testing.assert_allclose([pairs[0]["data_drop"], pairs[0]["perturbed_drop"]], [2, 2])


def test_ties_use_logit_tolerance_and_nonfinite_scores_fail():
    data = np.zeros((5, 2))
    perturb = np.tile([1e-7, -1e-7], (5, 1))
    assert ranking_table(data, perturb, 1e-6)[0]["tie_to_tie"] == 2
    assert ranking_table(data, perturb, 0)[0]["data_to_data"] == 1
    data[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ranking_table(data, perturb, 0)


def test_paired_sampling_uses_matched_rows_goals_and_is_reproducible():
    trajectories = Trajectories()
    trajectories.actions[:50] = 1
    first = sample_actions(trajectories, 200, 7, 0.1)
    second = sample_actions(trajectories, 200, 7, 0.1)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    rows, goals = first["row_ids"], first["goal_ids"]
    assert np.all(rows < goals) and np.all(rows // 64 == goals // 64)
    np.testing.assert_array_equal(first["data_actions"], np.clip(trajectories.actions[rows], -1+1e-5, 1-1e-5))
    assert (np.abs(first["perturbed_actions"]) <= 1).all()
    assert (first["perturbed_actions"] != first["data_actions"]).any()


def test_restore_online_logits_and_reject_wrong_step_or_head_count(tmp_path):
    trajectories = Trajectories()
    learner = create("dcrl", 5, 3, trajectories, "cpu")
    path = tmp_path / "model.ckpt"
    learner.save(path)
    with pytest.raises(ValueError, match="step"):
        load_online_critic(path)
    # Exercise the production checkpoint schema and dimensions with fixture weights.
    learner.agent = learner.agent.replace(network=learner.agent.network.replace(step=1_000_001))
    learner.save(path)
    model = load_online_critic(path)
    samples = sample_actions(trajectories, 19, 17, 0.1)
    demo, perturbed = score_actions(model, trajectories.obs, samples, 6)
    for actual, key in [(demo, "data_actions"), (perturbed, "perturbed_actions")]:
        reference = learner.agent.network.select("critic")(
            trajectories.obs[samples["row_ids"]], trajectories.obs[samples["goal_ids"], :2], samples[key])
        np.testing.assert_allclose(actual, reference, rtol=1e-5, atol=1e-5)
    two = create("dcrl", 2, 3, trajectories, "cpu")
    two.agent = two.agent.replace(network=two.agent.network.replace(step=1_000_001))
    two.save(path)
    with pytest.raises(ValueError, match="K=5"):
        load_online_critic(path)
