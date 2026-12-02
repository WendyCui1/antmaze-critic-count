"""Exercise the actual subprocess protocol using a deterministic test environment."""

import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluate_env import evaluate


# Mimic the D4RL proxy, including the unwrapped simulator seed method and
# noisy stdout. A varying horizon exercises masking finished lanes in a batch.
FAKE_GYM = """
import numpy as np

class Env:
    def __init__(self, name):
        self.name = name
        self.unwrapped = self
        self.wrapped_env = self
        self.target_goal = [np.random.random(), 0]
        print('environment created')

    def seed(self, seed):
        self.episode = seed

    def reset(self):
        self.t = 0
        self.target_goal = [np.random.random(), 0]
        offset = [3, 4] if self.episode % 2 else [0, 1]
        return self.observation(offset)

    def observation(self, offset):
        obs = np.full(29, self.episode, dtype=float)
        obs[:2] = np.asarray(self.target_goal) + offset
        return obs

    def step(self, action):
        assert np.all(np.abs(action) <= 1)
        self.t += 1
        done = self.t == 1 + self.episode % 2
        reward = float(done and self.episode % 3 == 0)
        if self.episode % 2:
            offset = [0, 2] if self.t == 1 else [0, 7]
        else:
            offset = [0, 0] if self.episode % 4 == 0 else [0, 3]
        return self.observation(offset), reward, done, {}

    def get_normalized_score(self, value):
        return value / 2

    def close(self):
        pass

make = Env
"""


class Policy:
    def __init__(self):
        self.goals = {}

    def act(self, states, goals):
        self.goals.update((int(state[2]), tuple(goal)) for state, goal in zip(states, goals))
        return np.full((len(states), 8), 2)


class BridgeTests(unittest.TestCase):
    @contextmanager
    def fake_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "gym.py").write_text(FAKE_GYM)
            (root / "d4rl.py").write_text("print('D4RL test registration')")
            with patch.dict(os.environ, {"PYTHONPATH": tmp}):
                yield

    def test_success_normalization_seeds_and_batched_v2_goal_resets(self):
        with self.fake_env():
            policy = Policy()
            result = evaluate(policy, "antmaze-large-play-v2", 10, 3, sys.executable)
            self.assertEqual(result, dict(success_rate=40, normalized_score=20,
                                          episodes=10, seed=3))
            self.assertEqual(set(policy.goals), set(range(3, 13)))
            self.assertEqual(len(set(policy.goals.values())), 10)
            again = Policy()
            evaluate(again, "antmaze-large-play-v2", 2, 3, sys.executable)
            self.assertEqual(again.goals[3], policy.goals[3])
            self.assertEqual(again.goals[4], policy.goals[4])

    def test_xy_distances_use_reset_and_terminal_states_for_each_episode(self):
        with self.fake_env():
            result = evaluate(Policy(), "antmaze-large-play-v2", 10, 3, sys.executable,
                              collect_distances=True)
        distances = result.pop("xy_distances")
        self.assertEqual(result, dict(success_rate=40, normalized_score=20, episodes=10, seed=3))
        self.assertEqual(set(distances), {"initial", "minimum", "final"})
        # Seeds 3 through 12 cover two batches, early-finishing lanes, and
        # episodes whose minimum occurs at reset, in the middle, or at the end.
        np.testing.assert_allclose(distances["initial"], [5, 1, 5, 1, 5, 1, 5, 1, 5, 1])
        np.testing.assert_allclose(distances["minimum"], [2, 0, 2, 1, 2, 0, 2, 1, 2, 0])
        np.testing.assert_allclose(distances["final"], [7, 0, 7, 3, 7, 0, 7, 3, 7, 0])
