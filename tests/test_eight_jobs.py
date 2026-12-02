"""Check the default H100 experiment at the CLI and worker process boundaries."""

import csv
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import run


PAIRS = (
    "crl-k2-75k", "crl-k5",
    "td3bc-k2", "td3bc-k5",
    "iql-k2", "iql-k5",
    "dcrl-k2", "dcrl-k5",
)
LEGACY = {"crl-k2", "crl-k5", "td3bc", "iql", "trl-k2", "trl-k5", "dcrl-k2", "dcrl-k5"}

# Every launched process must reach the barrier before any worker exits.
WORKER = """
import json, os, sys, time
from pathlib import Path

records = Path(os.environ["FAKE_WORKER_LOG"])
result = dict(args=sys.argv[1:], backend=Path(sys.argv[0]).name,
              gpu=os.environ["CUDA_VISIBLE_DEVICES"])
(records / f"{os.getpid()}.json").write_text(json.dumps(result))
deadline = time.monotonic() + 8
while len(list(records.glob("*.json"))) < 8:
    if time.monotonic() >= deadline:
        sys.exit(1)
    time.sleep(0.02)
"""


class EightJobSuiteTest(unittest.TestCase):
    def plan(self, *args):
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(run.main(["plan", *args]), 0)
        return list(csv.DictReader(StringIO(output.getvalue()), delimiter="\t"))

    def test_plan_pairs_matches_default_and_fixes_everything_except_critic_count(self):
        rows = self.plan("--suite", "pairs")
        self.assertEqual(self.plan(), rows)
        self.assertEqual(tuple(r["condition"] for r in rows), PAIRS)
        self.assertEqual({r["environment"] for r in rows}, {"antmaze-large-play-v2"})
        self.assertEqual({r["seed"] for r in rows}, {"0"})
        for left, right in zip(rows[::2], rows[1::2]):
            self.assertEqual((left["critics"], right["critics"]), ("2", "5"))
            self.assertEqual(left["updates"], right["updates"])
            self.assertEqual(left["eval_step:episodes"], right["eval_step:episodes"])
        self.assertEqual(rows[0]["updates"], "75000")

    def test_extended_plan_preserves_original_conditions_and_five_seeds(self):
        rows = self.plan("--suite", "extended")
        self.assertEqual(len(rows), 40)
        self.assertEqual({r["condition"] for r in rows}, LEGACY)
        for name in LEGACY:
            self.assertEqual({r["seed"] for r in rows if r["condition"] == name},
                             {"0", "1", "2", "3", "4"})

    def test_launch_starts_eight_concurrent_workers_then_summarizes_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records, output = root / "workers", root / "runs"
            records.mkdir()
            (root / "antmaze-large-play-v2.hdf5").touch()
            for backend in ["torch", "jax"]:
                interpreter = root / backend
                interpreter.write_text(f"#!{sys.executable}\n" + WORKER)
                interpreter.chmod(0o755)
            cmd = ["launch", "--data-dir", str(root), "--output", str(output)]
            with patch.dict(os.environ, TORCH_PYTHON=str(root / "torch"), JAX_PYTHON=str(root / "jax"),
                            FAKE_WORKER_LOG=str(records)), redirect_stdout(StringIO()):
                with patch.object(run, "summarize", return_value=0) as report:
                    self.assertEqual(run.main(cmd), 0)
                    report.assert_called_once_with(output / "pairs" / "full", False, suite="pairs")
            workers = [json.loads(p.read_text()) for p in records.glob("*.json")]
            self.assertEqual(Counter(w["gpu"] for w in workers), Counter(map(str, range(8))))
            for gpu, worker in enumerate(sorted(workers, key=lambda w: int(w["gpu"]))):
                argv = worker["args"]
                self.assertIn("train", argv)
                self.assertEqual(argv[argv.index("--condition") + 1], PAIRS[gpu])
                self.assertEqual(argv[argv.index("--seed") + 1], "0")
                self.assertEqual(argv[argv.index("--mode") + 1], "full")
                self.assertIn(argv[argv.index("--device") + 1], ("cuda", "cuda:0"))
                self.assertEqual(Path(argv[argv.index("--output") + 1]), output / "pairs")
                self.assertEqual(worker["backend"], "torch" if gpu < 6 else "jax")

    def test_summary_command_uses_the_requested_suite_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "runs"
            for options, suite, path in [
                ([], "pairs", output / "pairs" / "full"),
                (["--suite", "extended"], "extended", output / "full"),
            ]:
                with self.subTest(suite=suite), patch.object(run, "summarize", return_value=0) as report:
                    self.assertEqual(run.main(["summary", "--output", str(output), *options]), 0)
                    report.assert_called_once_with(path, False, suite=suite)
