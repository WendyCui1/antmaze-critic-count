"""State-based TRL / DCRL on compact D4RL AntMaze trajectories."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from vendor.dcrl.agents import dcrl_nstep, trl
from vendor.dcrl.utils.datasets import ConquerTRLDataset, Dataset, GCDataset


def _training_config(method, k, small):
    if method not in ("trl", "dcrl"):
        raise ValueError(f"Unknown transitive method {method!r}")
    if k not in (2, 5):
        raise ValueError("This comparison supports 2 or 5 critics")

    config = (trl if method == "trl" else dcrl_nstep).get_config()
    config.num_critics = k
    config.batch_size = 16 if small else 1024
    config.actor_hidden_dims = config.value_hidden_dims = (32, 32) if small else (512,) * 3
    config.discount = 0.99
    config.pe_type = "rpg"
    config.rpg.alpha = 0.7
    config.rpg.const_std = True
    config.expectile = 0.7
    config.lam = 0.0
    config.dataset.actor_p_trajgoal = 1.0
    config.dataset.actor_p_randomgoal = 0.0
    config.dataset.actor_geom_sample = False
    if method == "trl":
        # TRL's own AntMaze command distills full-state goals to XY.
        config.oracle_distill = True
    else:
        config.use_oracle_rep_goals = True
        config.ensemble_op = "mean"
        config.dc_expectile = 0.5
        config.first_factor_source = "online"
        config.second_factor_source = "target"
        config.dataset.n_slots = 8 if small else 128
        config.dataset.distill_n_step = 25
        config.dataset.slot_split_rule = "midpoint"
        config.dataset.emit_order = "deep_first"
        config.dataset.precompute_schedule = False
        config.dataset.include_base_cases = False
    return config


def _resolve_device(spec):
    if spec == "auto":
        return jax.devices()[0]
    platform, _, ordinal = spec.partition(":")
    devices = jax.devices("gpu" if platform == "cuda" else platform)
    index = int(ordinal or "0")
    if not 0 <= index < len(devices):
        raise ValueError(f"Device {spec} is outside the visible JAX devices {devices}")
    return devices[index]


@jax.jit
def _policy_mode(agent, observations, goals):
    dist = agent.network.select("actor")(observations, goals)
    return jnp.clip(dist.mode(), -1, 1)


class TransitiveLearner:
    def __init__(self, agent, dataset, device):
        self.agent = agent
        self.dataset = dataset
        self.device = device

    def update(self):
        batch = self.dataset.sample(self.agent.config["batch_size"])
        self.agent, info = self.agent.update(jax.device_put(batch, self.device))
        return {key: float(value) for key, value in jax.device_get(info).items()}

    def act(self, obs, goals):
        obs = jax.device_put(np.asarray(obs, dtype=np.float32), self.device)
        goals = jax.device_put(np.asarray(goals, dtype=np.float32), self.device)
        return np.asarray(_policy_mode(self.agent, obs, goals))

    def save(self, path: Path):
        """Flax msgpack with parameters, Adam state, optimizer step, and JAX key."""
        Path(path).write_bytes(serialization.to_bytes(self.agent))


def create(method: str, k: int, seed: int, data, device: str, small: bool = False):
    method = method.lower()
    config = _training_config(method, k, small)
    target = _resolve_device(device)
    compact = dict(data.compact())
    if compact["oracle_reps"].shape != (len(compact["observations"]), 2):
        raise ValueError("AntMaze requires one oracle XY goal for each recorded state")
    # Match the action preprocessing in the authors' environment loader.
    compact["actions"] = np.clip(compact["actions"], -1 + 1e-5, 1 - 1e-5)
    raw = Dataset.create(freeze=False, **compact, rng=np.random.RandomState(seed))
    if method == "trl":
        dataset = GCDataset(raw, config)
        agent_class = trl.TRLAgent
    else:
        dataset = ConquerTRLDataset(raw, config)
        agent_class = dcrl_nstep.DCRLNStepAgent
    with jax.default_device(target):
        batch = jax.device_put(dataset.sample(1), target)
        agent = agent_class.create(seed, batch, config.to_dict())
    if method == "dcrl":
        dataset.set_agent(agent)
    return TransitiveLearner(agent, dataset, target)
