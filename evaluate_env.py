"""Evaluate in a long-lived legacy Gym/D4RL subprocess, isolated from the learner."""
import contextlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np


ENV_IDS = ("antmaze-large-play-v2",)


def _seed_globals(seed):
    random.seed(seed)
    np.random.seed(seed)


def _send(pipe, message):
    pipe.write(json.dumps(message, allow_nan=False, separators=(",", ":")) + "\n")
    pipe.flush()


def _worker():
    # D4RL and MuJoCo print during import, construction, and goal resets. Keep
    # even native stdout writes off the protocol pipe.
    sys.stdout.flush()
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    import gym
    import d4rl  # noqa: F401 -- registers legacy AntMaze and its reference scores

    envs = []
    try:
        for line in sys.stdin:
            request = json.loads(line)
            op = request["op"]
            if op == "init":
                env_id = request["env_id"]
                if env_id not in ENV_IDS:
                    raise ValueError("unsupported environment: " + env_id)
                for _ in range(request["width"]):
                    _seed_globals(request["seed"])
                    envs.append(gym.make(env_id))
                response = {"ready": True}
            elif op == "reset":
                states, goals = [], []
                for i, seed in enumerate(request["seeds"]):
                    _seed_globals(seed)
                    env = envs[i]
                    core = env.unwrapped
                    # D4RL inserts its own ProxyEnv, whose inherited Gym seed
                    # method in some Gym versions does not seed the simulator.
                    getattr(core, "wrapped_env", core).seed(seed)
                    result = env.reset()
                    obs = result[0] if isinstance(result, tuple) else result
                    states.append(np.asarray(obs, dtype=np.float32).tolist())
                    goals.append(np.asarray(core.target_goal, dtype=np.float32).tolist())
                response = {"states": states, "goals": goals}
            elif op == "step":
                states, rewards, finished = [], [], []
                for i, action in zip(request["ids"], request["actions"]):
                    step = envs[i].step(np.asarray(action, dtype=np.float32))
                    obs, reward = step[:2]
                    done = step[2] if len(step) == 4 else (step[2] or step[3])
                    states.append(np.asarray(obs, dtype=np.float32).tolist())
                    rewards.append(float(reward))
                    finished.append(bool(done))
                response = {"states": states, "rewards": rewards, "finished": finished}
            elif op == "normalize":
                response = {"scores": [
                    float(envs[0].unwrapped.get_normalized_score(ret)) * 100.0
                    for ret in request["returns"]
                ]}
            elif op == "close":
                break
            else:
                raise ValueError("unexpected evaluation request " + str(op))
            _send(protocol, response)
    finally:
        for env in envs:
            env.close()
        protocol.close()


def evaluate(learner, env_id, episodes, seed, env_python=None, *, collect_distances=False):
    """Evaluate seeds seed+i, optionally recording each episode's XY goal distances."""
    if env_id not in ENV_IDS:
        raise ValueError("expected " + " or ".join(ENV_IDS))
    if episodes < 1 or seed < 0 or seed + episodes - 1 >= 2**32:
        raise ValueError("episodes must be positive and episode seeds must fit uint32")
    width = min(episodes, 8)
    command = [str(env_python or sys.executable), str(Path(__file__).resolve()), "--worker"]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def ask(op, **kwargs):
        _send(proc.stdin, {"op": op, **kwargs})
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(
                "Legacy AntMaze environment process exited; see its stderr. "
                "Set --env-python to an interpreter with Gym, D4RL and mujoco-py."
            )
        return json.loads(line)

    returns = np.zeros(episodes, dtype=np.float64)
    successes = np.zeros(episodes, dtype=bool)
    if collect_distances:
        initial = np.empty(episodes, dtype=np.float32)
        minimum = np.empty_like(initial)
        final = np.empty_like(initial)
    try:
        ask("init", env_id=env_id, seed=seed, width=width)
        for start in range(0, episodes, width):
            count = min(width, episodes - start)
            reset = ask("reset", seeds=list(range(seed + start, seed + start + count)))
            states = np.asarray(reset["states"], dtype=np.float32)
            goals = np.asarray(reset["goals"], dtype=np.float32)
            if states.shape != (count, 29) or goals.shape != (count, 2):
                raise ValueError("unexpected D4RL AntMaze observation/goal shape")
            ids = np.arange(count)
            if collect_distances:
                distances = np.linalg.norm(states[:, :2] - goals, axis=1)
                initial[start:start + count] = distances
                minimum[start:start + count] = distances
            for _ in range(1000):  # D4RL registers a 1000-step TimeLimit.
                actions = np.asarray(learner.act(states, goals[ids]), dtype=np.float32)
                if actions.shape != (len(ids), 8) or not np.isfinite(actions).all():
                    raise ValueError("expected finite policy actions shaped (batch, 8)")
                step = ask("step", ids=ids.tolist(), actions=np.clip(actions, -1, 1).tolist())
                rewards = np.asarray(step["rewards"])
                returns[start + ids] += rewards
                successes[start + ids] |= rewards > 0
                states = np.asarray(step["states"], dtype=np.float32)
                if collect_distances:
                    # Capture terminal observations before removing their lanes.
                    distances = np.linalg.norm(states[:, :2] - goals[ids], axis=1)
                    final[start + ids] = distances
                    minimum[start + ids] = np.minimum(minimum[start + ids], distances)
                active = ~np.asarray(step["finished"], dtype=bool)
                ids = ids[active]
                if not len(ids):
                    break
                states = states[active]
            else:
                raise RuntimeError("D4RL did not terminate at its registered episode limit")
        scores = ask("normalize", returns=returns.tolist())["scores"]
        _send(proc.stdin, {"op": "close"})
        proc.stdin.close()
        if proc.wait(timeout=30) != 0:
            raise RuntimeError("D4RL evaluation subprocess failed on exit")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        with contextlib.suppress(BrokenPipeError):
            proc.stdin.close()
        proc.stdout.close()
    result = {"success_rate": float(successes.mean() * 100),
              "normalized_score": float(np.mean(scores)), "episodes": episodes, "seed": seed}
    if collect_distances:
        result["xy_distances"] = {
            "initial": initial.tolist(), "minimum": minimum.tolist(), "final": final.tolist(),
        }
    return result


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    _worker()
