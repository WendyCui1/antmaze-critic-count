"""Offline D4RL AntMaze learners for the Table 1 CRL experiment."""

import copy
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


GAMMA = 0.99
LR = 3e-4


def mlp(input_dim, width, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, width), nn.ReLU(),
        nn.Linear(width, width), nn.ReLU(),
        nn.Linear(width, output_dim),
    )


def init_layers(model, kind):
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            if kind == "fan_avg":
                nn.init.xavier_uniform_(layer.weight)
            elif kind == "fan_in":
                bound = math.sqrt(3 / layer.in_features)
                nn.init.uniform_(layer.weight, -bound, bound)
            elif kind == "orthogonal":
                nn.init.orthogonal_(layer.weight, math.sqrt(2))
            nn.init.zeros_(layer.bias)


def future_indices(rows, ends, rng):
    """Inverse CDF of P(d | horizon H) proportional to gamma^d, d=1,...,H."""
    horizon = ends - rows
    if np.any(horizon < 1):
        raise ValueError("A CRL anchor must have a strictly later same-episode state.")
    log_gamma = math.log(GAMMA)
    quantile = np.log1p(rng.random(len(rows)) * np.expm1(log_gamma * horizon)) / log_gamma
    return rows + np.minimum(np.floor(quantile).astype(np.int64) + 1, horizon)


def normal_logcdf(z):
    # Direct erfc is accurate near the mean. The Gaussian tail expansion
    # avoids float32 underflow (and unstable gradients) for far-off actions.
    left = z.clamp_max(-12.)
    inv_square = left.reciprocal().square()
    series = 1 + inv_square * (-1 + inv_square * (3 - 15 * inv_square))
    asymptote = -0.5 * left.square() - torch.log(-left) - 0.5 * math.log(2 * math.pi)
    ordinary = (0.5 * torch.erfc(-z.clamp_min(-12.) / math.sqrt(2))).log()
    return torch.where(z < -12., asymptote + series.log(), ordinary)


class ContrastiveActor(nn.Module):
    def __init__(self, obs_dim, act_dim, width):
        super().__init__()
        self.network = mlp(obs_dim + 2, width, 2 * act_dim)
        init_layers(self.network, "fan_in")

    def forward(self, obs, goals):
        output = self.network(torch.cat((obs, goals), dim=-1))
        mean, scale = output.chunk(2, dim=-1)
        return mean, F.softplus(scale) + 1e-6

    @staticmethod
    def log_prob(mean, std, actions):
        # Match Acme's TanhTransformedDistribution, including average tail
        # densities on the last 0.001 at each boundary of the action box.
        limit = 0.999
        cutoff = math.atanh(limit)
        a = actions.clamp(-limit, limit)
        pre_tanh = a.atanh()
        middle = (-0.5 * ((pre_tanh - mean) / std).square() - std.log()
                  - 0.5 * math.log(2 * math.pi) - torch.log1p(-a.square()))
        left = normal_logcdf((-cutoff - mean) / std) - math.log(1 - limit)
        right = normal_logcdf((mean - cutoff) / std) - math.log(1 - limit)
        log_density = torch.where(a <= -limit, left, torch.where(a >= limit, right, middle))
        return log_density.sum(dim=-1)


class ContrastiveCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, width):
        super().__init__()
        self.state_action = mlp(obs_dim + act_dim, width, 16)
        self.goal = mlp(2, width, 16)
        init_layers(self, "fan_avg")


class IQLActor(nn.Module):
    def __init__(self, obs_dim, act_dim, width):
        super().__init__()
        self.network = mlp(obs_dim, width, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))
        init_layers(self.network, "orthogonal")

    def forward(self, observations):
        return self.network(observations).tanh()


def optimize(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def min_target_q(target_critics, pairs):
    return torch.stack([head(pairs).flatten() for head in target_critics]).amin(dim=0)


@torch.no_grad()
def polyak(target, online):
    for dest, src in zip(target.parameters(), online.parameters()):
        dest.lerp_(src, 0.005)


class Learner(nn.Module):
    def __init__(self, method, k, seed, data, device, small):
        super().__init__()
        self.method = method
        self.k = k
        self.seed = seed
        self.small = small
        self.data = data
        self.device = torch.device(device)
        self.obs_dim = data.observations.shape[1]
        self.act_dim = data.actions.shape[1]
        self.step = 0
        self.rng = np.random.default_rng(seed)
        # Independent stream so changing K or inserting evaluations does not
        # change batches, goals or reparameterization noise in a paired run.
        self.noise_rng = torch.Generator(device="cpu").manual_seed(seed)
        self.optimizers = {}
        self.indices = np.asarray(data.valid_indices)
        if not len(self.indices):
            raise ValueError("No valid training transitions.")

    def finish_init(self, adam_eps=1e-8):
        self.to(self.device)
        for name in ("actor", "critics", "value"):
            if hasattr(self, name):
                self.optimizers[name] = torch.optim.Adam(getattr(self, name).parameters(), lr=LR, eps=adam_eps)

    def tensor(self, value):
        return torch.as_tensor(value, device=self.device, dtype=torch.float32)

    def noise(self, shape):
        return torch.randn(shape, generator=self.noise_rng, dtype=torch.float32).to(self.device)

    def sample_rows(self):
        return self.indices[self.rng.integers(len(self.indices), size=self.batch_size)]

    def transition(self):
        rows = self.sample_rows()
        d = self.data
        return (self.tensor(d.observations[rows]), self.tensor(d.actions[rows]),
                self.tensor(d.next_observations[rows]), self.tensor(d.rewards[rows]).view(-1),
                1 - self.tensor(d.terminals[rows]).view(-1))

    @torch.inference_mode()
    def act(self, obs, goals):
        obs = self.tensor(obs)
        if self.method == "crl":
            mean, _ = self.actor(obs, self.tensor(goals))
            action = mean.tanh()
        else:
            action = self.actor(obs)
        return action.cpu().numpy()

    def save(self, path: Path):
        torch.save({
            "method": self.method, "k": self.k, "seed": self.seed, "small": self.small,
            "step": self.step, "obs_dim": self.obs_dim, "act_dim": self.act_dim,
            "model": self.state_dict(), "rng": self.rng.bit_generator.state,
            "noise_rng": self.noise_rng.get_state(),
            "optimizers": {k: opt.state_dict() for k, opt in self.optimizers.items()},
        }, path)

    def load(self, path: Path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("method", "k", "seed", "small", "obs_dim", "act_dim"):
            if saved[key] != getattr(self, key):
                raise ValueError(f"Checkpoint mismatch for {key}")
        self.load_state_dict(saved["model"])
        for name, payload in saved["optimizers"].items():
            self.optimizers[name].load_state_dict(payload)
        self.step = saved["step"]
        self.rng.bit_generator.state = saved["rng"]
        self.noise_rng.set_state(saved["noise_rng"])


class CRL(Learner):
    def __init__(self, method, k, seed, data, device, small):
        super().__init__(method, k, seed, data, device, small)
        self.indices = np.asarray(getattr(data, "crl_valid_indices", data.valid_indices))
        self.crl_ends = getattr(data, "crl_episode_ends", data.episode_ends)
        if not len(self.indices) or np.any(self.crl_ends[self.indices] <= self.indices):
            raise ValueError("CRL requires anchors in completed trajectories with a later state.")
        width = 32 if small else 1024
        self.batch_size = 16 if small else 1024
        self.actor = ContrastiveActor(self.obs_dim, self.act_dim, width)
        self.critics = nn.ModuleList(
            ContrastiveCritic(self.obs_dim, self.act_dim, width) for _ in range(k)
        )
        # The original CRL builder specifies this epsilon for both Adam optimizers.
        self.finish_init(adam_eps=1e-7)
        self.register_buffer("pair_labels", torch.eye(self.batch_size, device=self.device),
                             persistent=False)

    def update(self):
        rows = self.sample_rows()
        future = future_indices(rows, self.crl_ends[rows], self.rng)
        obs = self.tensor(self.data.observations[rows])
        action = self.tensor(self.data.actions[rows])
        goals = self.tensor(self.data.observations[future, :2])
        goal_vectors = [head.goal(goals) for head in self.critics]
        batch_pairs = torch.cat((obs, action), dim=-1)
        losses = []
        for head, goal_vec in zip(self.critics, goal_vectors):
            logits = head.state_action(batch_pairs) @ goal_vec.T
            losses.append(F.binary_cross_entropy_with_logits(logits, self.pair_labels))
        critic_loss = torch.stack(losses).mean()

        # Both gradients use the pre-update critic. Only the actor's action
        # needs a gradient through the corresponding state-action encoders.
        self.critics.requires_grad_(False)
        mean, std = self.actor(obs, goals)
        policy_action = (mean + std * self.noise(mean.shape)).tanh()
        policy_pairs = torch.cat((obs, policy_action), dim=-1)
        scores = torch.stack([
            (head.state_action(policy_pairs) * goal_vec.detach()).sum(dim=-1)
            for head, goal_vec in zip(self.critics, goal_vectors)
        ])
        min_score = scores.min(dim=0).values
        bc_loss = -self.actor.log_prob(mean, std, action).mean()
        actor_loss = 0.05 * bc_loss - 0.95 * min_score.mean()
        optimize(self.optimizers["actor"], actor_loss)
        self.critics.requires_grad_(True)
        optimize(self.optimizers["critics"], critic_loss)
        self.step += 1
        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item(),
                "bc_loss": bc_loss.item(), "actor_min_logit": min_score.mean().item()}


class TD3BC(Learner):
    def __init__(self, method, k, seed, data, device, small):
        super().__init__(method, k, seed, data, device, small)
        width = 32 if small else 256
        self.batch_size = 16 if small else 256
        self.actor = nn.Sequential(mlp(self.obs_dim, width, self.act_dim), nn.Tanh())
        self.critics = nn.ModuleList(mlp(self.obs_dim + self.act_dim, width, 1) for _ in range(k))
        self.target_actor = copy.deepcopy(self.actor).requires_grad_(False)
        self.target_critics = copy.deepcopy(self.critics).requires_grad_(False)
        self.finish_init()

    def update(self):
        obs, action, next_obs, reward, mask = self.transition()
        with torch.no_grad():
            noise = (self.noise(action.shape) * 0.2).clamp(-0.5, 0.5)
            next_action = (self.target_actor(next_obs) + noise).clamp(-1, 1)
            next_pair = torch.cat((next_obs, next_action), -1)
            next_q = min_target_q(self.target_critics, next_pair)
            target = reward + GAMMA * mask * next_q
        pairs = torch.cat((obs, action), -1)
        critic_loss = sum(F.mse_loss(head(pairs).flatten(), target) for head in self.critics)
        optimize(self.optimizers["critics"], critic_loss)
        self.step += 1
        metrics = {"critic_loss": critic_loss.item()}
        if self.step % 2 == 0:
            self.critics.requires_grad_(False)
            policy_action = self.actor(obs)
            q1 = self.critics[0](torch.cat((obs, policy_action), -1))
            weight = 2.5 / q1.detach().abs().mean().clamp_min(1e-8)
            actor_loss = F.mse_loss(policy_action, action) - weight * q1.mean()
            optimize(self.optimizers["actor"], actor_loss)
            self.critics.requires_grad_(True)
            polyak(self.target_actor, self.actor)
            polyak(self.target_critics, self.critics)
            metrics["actor_loss"] = actor_loss.item()
        return metrics


class IQL(Learner):
    def __init__(self, method, k, seed, data, device, small):
        super().__init__(method, k, seed, data, device, small)
        width = 32 if small else 256
        self.batch_size = 16 if small else 256
        self.actor = IQLActor(self.obs_dim, self.act_dim, width)
        self.critics = nn.ModuleList(mlp(self.obs_dim + self.act_dim, width, 1) for _ in range(2))
        self.value = mlp(self.obs_dim, width, 1)
        init_layers(self.critics, "orthogonal")
        init_layers(self.value, "orthogonal")
        # Construct the original twins and V first: extending the ensemble
        # must preserve their original seed-dependent parameter draws.
        for _ in range(2, k):
            head = mlp(self.obs_dim + self.act_dim, width, 1)
            init_layers(head, "orthogonal")
            self.critics.append(head)
        self.target_critics = copy.deepcopy(self.critics).requires_grad_(False)
        self.finish_init()

    def update(self):
        obs, action, next_obs, reward, mask = self.transition()
        action = action.clamp(-1 + 1e-5, 1 - 1e-5)
        pairs = torch.cat((obs, action), -1)
        with torch.no_grad():
            target_q = min_target_q(self.target_critics, pairs)
        diff = target_q - self.value(obs).flatten()
        value_loss = (torch.where(diff > 0, 0.9, 0.1) * diff.square()).mean()
        optimize(self.optimizers["value"], value_loss)
        with torch.no_grad():
            advantage = target_q - self.value(obs).flatten()
            weight = (10 * advantage).clamp_max(math.log(100)).exp()
            target = (reward - 1) + GAMMA * mask * self.value(next_obs).flatten()

        mean = self.actor(obs)
        std = self.actor.log_std.clamp(-5, 2).exp()
        log_prob = torch.distributions.Normal(mean, std, validate_args=False).log_prob(action).sum(-1)
        actor_loss = -(weight * log_prob).mean()
        lr = LR * 0.5 * (1 + math.cos(math.pi * min(self.step / 1_000_000, 1)))
        self.optimizers["actor"].param_groups[0]["lr"] = lr
        optimize(self.optimizers["actor"], actor_loss)
        critic_loss = sum(F.mse_loss(head(pairs).flatten(), target) for head in self.critics)
        optimize(self.optimizers["critics"], critic_loss)
        polyak(self.target_critics, self.critics)
        self.step += 1
        return {"value_loss": value_loss.item(), "actor_loss": actor_loss.item(),
                "critic_loss": critic_loss.item(), "actor_lr": lr}


def create(method: str, k: int, seed: int, data, device: str, small: bool = False):
    methods = {"crl": CRL, "td3bc": TD3BC, "iql": IQL}
    if method not in methods:
        raise ValueError(f"Unknown torch method {method!r}")
    if k not in (2, 5):
        raise ValueError("Supported critic counts are K=2 and K=5.")
    # Initialize on CPU, then transfer. Actor and the first two critics are
    # initialized identically in both conditions of each method at a given seed.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        return methods[method](method, k, seed, data, device, small)
