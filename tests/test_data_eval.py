"""Exercise the actual subprocess protocol using a deterministic test environment."""

import os
import sys
import tempfile
import unittest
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
        return np.full(29, self.episode)

    def step(self, action):
        assert np.all(np.abs(action) <= 1)
        self.t += 1
        done = self.t == 1 + self.episode % 2
        reward = float(done and self.episode % 3 == 0)
        return np.full(29, self.episode), reward, done, {}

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
        self.goals.update((int(state[0]), tuple(goal)) for state, goal in zip(states, goals))
        return np.full((len(states), 8), 2)


class BridgeTests(unittest.TestCase):
    def test_success_normalization_seeds_and_batched_v2_goal_resets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "gym.py").write_text(FAKE_GYM)
            (root / "d4rl.py").write_text("print('D4RL test registration')")
            with patch.dict(os.environ, {"PYTHONPATH": tmp}):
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
