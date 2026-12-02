"""Read Berkeley D4RL AntMaze data for goal relabeling and TD baselines."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


DATASET_SHA256 = {
    2: "6d353df2457829925d7f9d4b0215587469908bd57478ea76f16417cfa944f471",
}


def version_number(version):
    suffix = str(version).removeprefix("antmaze-large-play-").removeprefix("v")
    if suffix != "2":
        raise ValueError("this study uses D4RL antmaze-large-play-v2")
    return int(suffix)


def verify_dataset_identity(path, version):
    version = version_number(version)
    sha = hashlib.sha256()
    with Path(path).open("rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            sha.update(block)
    digest = sha.hexdigest()
    if digest != DATASET_SHA256[version]:
        raise ValueError(f"SHA-256 mismatch for antmaze-large-play-v{version}: {digest}")
    return digest


@dataclass
class AntMazeData:
    observations: np.ndarray
    actions: np.ndarray
    next_observations: np.ndarray
    rewards: np.ndarray
    terminals: np.ndarray
    valid_indices: np.ndarray
    episode_ends: np.ndarray
    crl_valid_indices: np.ndarray
    crl_episode_ends: np.ndarray
    diagnostics: dict

    def compact(self):
        """OGBench uses physical trajectory ends and shifts one row for successors."""
        ends = np.arange(len(self.observations)) == self.episode_ends
        return dict(observations=self.observations, actions=self.actions,
                    terminals=ends.astype(np.float32), valids=(~ends).astype(np.float32),
                    oracle_reps=self.observations[:, :2])


def _vector(file, key, n, dtype):
    a = np.asarray(file[key])
    if a.shape not in ((n,), (n, 1)):
        raise ValueError(f"invalid {key} shape {a.shape}, expected {n} scalar rows")
    a = a.reshape(n)
    if not np.isfinite(a).all():
        raise ValueError(f"non-finite values in {key}")
    if dtype is bool and not np.isin(a, (0, 1)).all():
        raise ValueError(f"invalid boolean markers in {key}")
    return a.astype(dtype, copy=False)


def _physical_resets(file, obs):
    """Compare the generator's post-action simulator state against the next row."""
    n = len(obs)
    reset = np.zeros(n, dtype=bool)
    for key, start, stop in (("infos/qpos", 0, 15), ("infos/qvel", 15, 29)):
        data = file[key]
        if data.shape != (n, stop - start):
            raise ValueError(f"invalid simulator state shape for {key}: {data.shape}")
        for first in range(0, n - 1, 65536):
            last = min(first + 65536, n - 1)
            simulator = data[first:last]
            if not np.isfinite(simulator).all():
                raise ValueError(f"non-finite simulator state in {key}")
            match = np.isclose(simulator, obs[first + 1:last + 1, start:stop],
                               rtol=1e-5, atol=1e-5)
            reset[first:last] |= ~np.all(match, axis=1)
    return reset


def _ends_per_row(boundaries):
    ends = np.flatnonzero(boundaries)
    if not len(ends) or ends[-1] != len(boundaries) - 1:
        ends = np.append(ends, len(boundaries) - 1)
    return np.repeat(ends, np.diff(ends, prepend=-1))


def load_data(path, version):
    """Load original 29-D states and raw rewards, with distinct TD and goal sampling."""
    version = version_number(version)
    with h5py.File(path, "r") as file:
        required = {"observations", "actions", "terminals", "timeouts", "rewards",
                    "infos/goal", "infos/qpos", "infos/qvel"}
        missing = [key for key in sorted(required) if key not in file]
        if missing:
            raise ValueError(f"missing D4RL keys: {missing}")
        raw_obs = file["observations"]
        n = len(raw_obs)
        if n < 2 or raw_obs.shape != (n, 29) or file["actions"].shape != (n, 8):
            raise ValueError("expected at least two rows of AntMaze 29-D states and 8-D actions")
        if file["infos/goal"].shape != (n, 2):
            raise ValueError("expected two goal coordinates per AntMaze row")
        # Offset views share one array. The padded final successor is never sampled.
        padded = np.empty((n + 1, 29), dtype=np.float32)
        raw_obs.read_direct(padded, dest_sel=np.s_[:n])
        padded[-1] = padded[-2]
        obs, successors = padded[:-1], padded[1:]
        actions = np.asarray(file["actions"], dtype=np.float32)
        if not np.isfinite(obs).all() or not np.isfinite(actions).all():
            raise ValueError("non-finite observation or action in D4RL data")
        rewards = _vector(file, "rewards", n, np.float32)
        terminals = _vector(file, "terminals", n, bool)
        timeouts = _vector(file, "timeouts", n, bool)
        physical = _physical_resets(file, obs)

    # There is no next row to compare at the end of the file.
    false_timeouts = (timeouts & ~physical)[:-1].sum()
    missed_timeouts = (physical & ~timeouts)[:-1].sum()
    if false_timeouts or missed_timeouts:
        raise ValueError("v2 timeout markers disagree with the recorded simulator state")
    physical_ends = _ends_per_row(physical)
    # Reverb only inserts complete timeout-delimited trajectories. A row at
    # LAST has an observation for future goals but no recorded outgoing action.
    completed = np.flatnonzero(timeouts)
    rows = np.arange(n)
    # Official d4rl.qlearning_dataset drops timeout rows and the last row.
    valid = np.flatnonzero(~timeouts[:-1])
    crl_valid = valid[valid < completed[-1]] if len(completed) else valid[:0]
    diagnostics = dict(version=version, rows=n, valid_transitions=int(valid.size),
                       terminal_rows=int(terminals.sum()), timeout_rows=int(timeouts.sum()),
                       physical_resets=int(physical.sum()),
                       timeout_false_positives=int(false_timeouts),
                       timeout_false_negatives=int(missed_timeouts),
                       physical_trajectories=int((physical_ends == rows).sum()),
                       crl_completed_trajectories=int(len(completed)),
                       crl_valid_transitions=int(crl_valid.size))
    return AntMazeData(obs, actions, successors, rewards, terminals, valid, physical_ends,
                       crl_valid, physical_ends, diagnostics)
