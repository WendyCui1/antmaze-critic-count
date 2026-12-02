import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from algorithms.torch_agents import create
from scripts.diagnose_crl import probe, audit_artifacts
from types import SimpleNamespace


class DiagnosticTest(unittest.TestCase):
    def test_collapsed_model_reports_ties_and_ignores_goals(self):
        n = 50
        data = SimpleNamespace(observations=np.ones((n,29), np.float32),
                               actions=np.zeros((n,8), np.float32), valid_indices=np.arange(n-1),
                               episode_ends=np.full(n,n-1), crl_valid_indices=np.arange(n-1),
                               crl_episode_ends=np.full(n,n-1))
        learner = create("crl", 2, 0, data, "cpu", small=True)
        with torch.no_grad():
            for param in learner.parameters():
                param.zero_()
        report = probe(learner, data, np.arange(8), np.arange(1,9))
        self.assertEqual(report["actor"]["mean_abs_change_when_goal_shuffled"], 0)
        self.assertEqual(report["actor"]["mode_saturation_fraction"], 0)
        for head in report["critics"]:
            self.assertEqual(head["positive_minus_negative_logit"], 0)
            self.assertEqual(head["win_vs_shuffled_goal_ties_half"], .5)

    def test_distinguishes_disagreement_from_valid_zero(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "episode").mkdir()
            spec = {"seed":0, "condition":"crl-k5", "env":"antmaze-large-play-v2",
                    "mode":"full", "steps":75000, "eval_episodes":{"75000":1000},
                    "protocol":{"method":"crl","k":5,"steps":75000,"version":2},
                    "code_sha256":"a"*64,"data_sha256":"d"*64}
            ev = {"75000":{"episodes":1000,"seed":1075000,"success_rate":0.0,"normalized_score":0.0}}
            (directory / "result.json").write_text(json.dumps(dict(spec=spec, evaluations=ev, attempt="episode")))
            (directory / "episode" / "evaluations.json").write_text(json.dumps(ev))
            (directory / "episode" / "metrics.jsonl").write_text(json.dumps({"step":75000,"metrics":{"critic_loss":0.008}})+"\n")
            self.assertEqual(audit_artifacts(directory, "crl-k5")["evaluation"]["success_rate"], 0)
            ev["75000"]["success_rate"] = 1.0
            (directory / "episode" / "evaluations.json").write_text(json.dumps(ev))
            with self.assertRaisesRegex(ValueError, "evaluations"):
                audit_artifacts(directory, "crl-k5")
