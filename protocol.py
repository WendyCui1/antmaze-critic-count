"""Training budgets, evaluation endpoints and independent random seeds."""

from dataclasses import dataclass
from statistics import mean

SEEDS = tuple(range(5))


@dataclass(frozen=True)
class Condition:
    method: str
    k: int
    steps: int
    version: int = 2

    @property
    def env(self):
        return f"antmaze-large-play-v{self.version}"

    @property
    def backend(self):
        return "jax" if self.method in {"trl", "dcrl"} else "torch"

    @property
    def metric(self):
        return "normalized_score" if self.method in {"td3bc", "iql"} else "success_rate"


CONDITIONS = {
    "crl-k2": Condition("crl", 2, 150_000),
    "crl-k5": Condition("crl", 5, 75_000),
    "td3bc": Condition("td3bc", 2, 1_000_000),
    "iql": Condition("iql", 2, 1_000_000),
    "trl-k2": Condition("trl", 2, 1_000_000),
    "trl-k5": Condition("trl", 5, 1_000_000),
    "dcrl-k2": Condition("dcrl", 2, 1_000_000),
    "dcrl-k5": Condition("dcrl", 5, 1_000_000),
}
LEGACY_CONDITIONS = tuple(CONDITIONS)
CONDITIONS.update({
    "crl-k2-75k": Condition("crl", 2, 75_000),
    "td3bc-k2": Condition("td3bc", 2, 1_000_000),
    "td3bc-k5": Condition("td3bc", 5, 1_000_000),
    "iql-k2": Condition("iql", 2, 1_000_000),
    "iql-k5": Condition("iql", 5, 1_000_000),
})

STUDY_PAIRS = {
    "crl": ("crl-k2-75k", "crl-k5"),
    "td3bc": ("td3bc-k2", "td3bc-k5"),
    "iql": ("iql-k2", "iql-k5"),
    "dcrl": ("dcrl-k2", "dcrl-k5"),
}


def checkpoints(c):
    if c.method == "crl":
        return {step: 1000 for step in (75_000, 150_000) if step <= c.steps}
    if c.method == "td3bc":
        return {step: 10 for step in range(955_000, 1_000_001, 5_000)}
    return {c.steps: 100}


def eval_seed(seed, step, method):
    if method == "td3bc":
        return seed + 100
    # Shared initial-state stream for the same checkpoint, K=2 and K=5.
    return 1_000_000 + seed * 10_000_000 + step


def score_at(c, evaluations, paired=False):
    if paired and c.method == "crl":
        steps = [75_000]
    elif c.method == "td3bc":
        steps = list(checkpoints(c))
    else:
        steps = [c.steps]
    return mean(evaluations[str(step)][c.metric] for step in steps)
