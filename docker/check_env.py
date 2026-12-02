"""Run a complete rollout through the actual learner-to-D4RL evaluation pipe."""
import os

import numpy as np
from evaluate_env import evaluate


class ZeroPolicy:
    def act(self, states, goals):
        assert states.shape[1] == 29 and goals.shape[1] == 2
        assert np.isfinite(states).all() and np.isfinite(goals).all()
        return np.zeros((len(states), 8), dtype=np.float32)


if __name__ == "__main__":
    env_id = "antmaze-large-play-v2"
    stats = evaluate(ZeroPolicy(), env_id, episodes=1, seed=0, env_python=os.environ["ENV_PYTHON"])
    assert stats["success_rate"] == stats["normalized_score"]
    print(f"Legacy D4RL reset, step, termination and normalized return OK for {env_id}: {stats}")
