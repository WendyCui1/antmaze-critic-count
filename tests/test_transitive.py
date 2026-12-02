from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from flax import serialization

from algorithms.transitive import create


class Trajectories:
    """Three disconnected synthetic AntMaze episodes with distinctive XY positions."""

    def __init__(self):
        rng = np.random.default_rng(23)
        self.obs = rng.normal(size=(192, 29)).astype(np.float32)
        self.obs[:, 0] = np.repeat([0, 1, 2], 64)
        self.actions = rng.uniform(-1, 1, (192, 8)).astype(np.float32)

    def compact(self):
        terminals = np.zeros(len(self.obs), dtype=np.float32)
        terminals[63::64] = 1
        return dict(observations=self.obs, actions=self.actions, terminals=terminals,
                    valids=1 - terminals, oracle_reps=self.obs[:, :2])


@pytest.mark.parametrize("method", ["trl", "dcrl"])
@pytest.mark.parametrize("k", [2, 5])
def test_update_policy_and_checkpoint(method, k, tmp_path: Path):
    data = Trajectories()
    learner = create(method, k, 7, data, "cpu", small=True)
    batch = learner.dataset.sample(16)
    obs = batch["observations"] if method == "trl" else batch["critic_observations"]
    assert batch["value_goals"].shape == (16, 2)
    np.testing.assert_array_equal(batch["value_goals"][:, 0], obs[:, 0])
    np.testing.assert_array_equal(batch["value_midpoint_observations"][:, 0], obs[:, 0])

    def logits(which):
        goals = data.obs[:8] if method == "trl" and which != "oracle_critic" else data.obs[:8, :2]
        return np.asarray(learner.agent.network.select(which)(
            data.obs[:8], goals, data.actions[:8]
        ))

    before = logits("critic")
    assert before.shape == (k, 8)
    np.testing.assert_array_equal(before, logits("target_critic"))
    assert len(np.unique(before, axis=0)) == k
    actions = learner.agent.network.select("actor")(batch["observations"], batch["actor_goals"]).mode()
    actor_critic = "oracle_critic" if method == "trl" else "critic"
    actor_heads_before = logits(actor_critic)
    head_scores = learner.agent.network.select(actor_critic)(
        batch["observations"], batch["actor_goals"], jnp.clip(actions, -1, 1)
    )
    if method == "dcrl":
        _, actor_info = learner.agent.actor_loss(batch, learner.agent.network.params, learner.agent.rng)
    else:
        _, actor_info = learner.agent.actor_loss(batch, learner.agent.network.params)
    np.testing.assert_allclose(actor_info["q_mean"], np.min(head_scores, axis=0).mean(), atol=1e-6)
    info = learner.update()
    assert np.isfinite(list(info.values())).all()
    assert np.any(before != logits("critic"), axis=1).all()
    assert np.any(actor_heads_before != logits(actor_critic), axis=1).all()

    state = learner.dataset.rng.get_state()
    key = np.asarray(learner.agent.rng).copy()
    actions = learner.act(data.obs[:8], data.obs[:8, :2])
    assert actions.shape == (8, 8)
    assert np.isfinite(actions).all() and np.max(np.abs(actions)) <= 1
    np.testing.assert_array_equal(actions, learner.act(data.obs[:8], data.obs[:8, :2]))
    np.testing.assert_array_equal(key, learner.agent.rng)
    np.testing.assert_array_equal(state[1], learner.dataset.rng.get_state()[1])
    assert state[2:] == learner.dataset.rng.get_state()[2:]

    path = tmp_path / "checkpoint"
    learner.save(path)
    restored = serialization.from_bytes(learner.agent, path.read_bytes())
    expected = jnp.clip(restored.network.select("actor")(data.obs[:8], data.obs[:8, :2]).mode(), -1, 1)
    np.testing.assert_allclose(actions, expected, atol=1e-6)
