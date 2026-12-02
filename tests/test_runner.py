import argparse
import json
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import run
from protocol import CONDITIONS, SEEDS, checkpoints, eval_seed
from report import summarize


class FakeLearner:
    def update(self):
        return {"loss": 0.25}

    def save(self, path):
        path.write_bytes(b"fixture")


class RunnerTest(unittest.TestCase):
    @contextmanager
    def fake_modules(self, fail_eval=False):
        def evaluate(learner, env, episodes, seed, env_python=None):
            if fail_eval:
                raise RuntimeError("fixture evaluation failed")
            return dict(
                success_rate=25.0, normalized_score=50.0, episodes=episodes, seed=seed
            )

        mods = {
            "antmaze_data": SimpleNamespace(
                load_data=lambda *args: object(),
                verify_dataset_identity=lambda *args: "test-hash",
            ),
            "evaluate_env": SimpleNamespace(evaluate=evaluate),
            "algorithms.torch_agents": SimpleNamespace(
                create=lambda *a, **kw: FakeLearner()
            ),
        }
        with patch.dict(sys.modules, mods), redirect_stdout(StringIO()):
            yield

    def test_failed_attempt_then_retry_and_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = argparse.Namespace(
                condition="crl-k2",
                seed=0,
                mode="smoke",
                data_dir=root,
                output=root,
                device="cpu",
                env_python=None,
            )
            folder = root / "smoke" / "crl-k2" / "seed-0"
            with (
                self.fake_modules(fail_eval=True),
                self.assertRaisesRegex(RuntimeError, "fixture"),
            ):
                run.run_training(args)
            self.assertFalse((folder / "result.json").exists())
            with self.fake_modules():
                run.run_training(args)
                run.run_training(args)
            obj = json.loads((folder / "result.json").read_text())
            self.assertEqual(list(obj["evaluations"]), ["2"])
            self.assertEqual(len(list((folder / "attempts").iterdir())), 2)
            self.assertTrue((folder / obj["attempt"] / "model.ckpt").exists())

    def test_summary_rejects_missing_runs_and_mixed_data(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            self.assertEqual(summarize(root, False), 1)
            for name, seed in run.all_jobs(suite="extended"):
                c = CONDITIONS[name]
                counts = {str(step): n for step, n in checkpoints(c).items()}
                spec = dict(
                    mode="full",
                    condition=name,
                    seed=seed,
                    env=c.env,
                    steps=c.steps,
                    protocol=asdict(c),
                    eval_episodes=counts,
                    data_sha256=c.env,
                    code_sha256="code",
                )
                ev = {
                    s: dict(
                        episodes=n,
                        seed=eval_seed(seed, int(s), c.method),
                        success_rate=50.0,
                        normalized_score=60.0,
                    )
                    for s, n in counts.items()
                }
                path = root / name / f"seed-{seed}" / "result.json"
                path.parent.mkdir(parents=True)
                run.put_json(path, dict(spec=spec, evaluations=ev))
            self.assertEqual(summarize(root, False), 0)
            self.assertEqual(
                len((root / "paired_seeds.csv").read_text().splitlines()), 16
            )
            obj = json.loads(path.read_text())
            obj["spec"]["data_sha256"] = "different-hash"
            run.put_json(path, obj)
            with self.assertRaisesRegex(ValueError, "Mixed"):
                summarize(root, False)
