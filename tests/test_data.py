import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from antmaze_data import load_data, verify_dataset_identity


def make_data(path, *, timeout_row=3):
    n = 8
    obs = np.arange(n * 29, dtype=np.float32).reshape(n, 29)
    sim = np.vstack((obs[1:], obs[-1:])).copy()
    sim[3, 0] = -100  # A real physical reset between rows 3 and 4.
    terminals = np.arange(n) == 1  # Reward during a continuous trajectory.
    with h5py.File(path, "w") as f:
        f["observations"] = obs
        f["actions"] = np.zeros((n, 8), dtype=np.float32)
        f["rewards"] = terminals.astype(np.float32)
        f["terminals"] = terminals
        f["timeouts"] = np.arange(n) == timeout_row
        f["infos/goal"] = np.zeros((n, 2), dtype=np.float32)
        f["infos/qpos"] = sim[:, :15]
        f["infos/qvel"] = sim[:, 15:]


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "data.hdf5"

    def test_v2_crl_flushes_only_complete_episodes(self):
        make_data(self.path)
        d = load_data(self.path, "antmaze-large-play-v2")
        np.testing.assert_array_equal(d.episode_ends, [3, 3, 3, 3, 7, 7, 7, 7])
        np.testing.assert_array_equal(d.crl_episode_ends, d.episode_ends)
        np.testing.assert_array_equal(d.crl_valid_indices, [0, 1, 2])
        np.testing.assert_array_equal(d.valid_indices, [0, 1, 2, 4, 5, 6])
        compact = d.compact()
        np.testing.assert_array_equal(compact["terminals"], [0, 0, 0, 1, 0, 0, 0, 1])
        np.testing.assert_array_equal(compact["valids"], 1 - compact["terminals"])
        np.testing.assert_array_equal(compact["oracle_reps"], d.observations[:, :2])
        self.assertTrue(d.terminals[1])
        self.assertFalse(d.terminals[3])

    def test_td_reproduces_qlearning_with_original_success_terminal(self):
        make_data(self.path)
        d = load_data(self.path, "v2")
        np.testing.assert_array_equal(d.valid_indices, [0, 1, 2, 4, 5, 6])
        np.testing.assert_array_equal(d.next_observations[d.valid_indices],
                                      d.observations[d.valid_indices + 1])
        self.assertTrue(d.terminals[1])
        self.assertFalse(d.terminals[3])
        self.assertEqual(d.episode_ends[2], 3)
        self.assertEqual(d.diagnostics["timeout_false_positives"], 0)
        self.assertEqual(d.diagnostics["timeout_false_negatives"], 0)

    def test_v2_rejects_wrong_schema_or_misaligned_resets(self):
        make_data(self.path, timeout_row=2)
        with self.assertRaisesRegex(ValueError, "timeout markers"):
            load_data(self.path, 2)
        with h5py.File(self.path, "a") as f:
            del f["infos/qvel"]
        with self.assertRaisesRegex(ValueError, "missing"):
            load_data(self.path, 2)

    def test_dataset_identity_rejects_a_replacement_file(self):
        make_data(self.path)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            verify_dataset_identity(self.path, 2)
