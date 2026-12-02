import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from io import StringIO
from pathlib import Path

from protocol import CONDITIONS, LEGACY_CONDITIONS, SEEDS, STUDY_PAIRS, checkpoints, eval_seed, score_at
from report import paired_rows, summarize


class ProtocolTest(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(
            len({(name, seed) for name in LEGACY_CONDITIONS for seed in SEEDS}), 40
        )
        self.assertEqual(
            {c.env for c in CONDITIONS.values()}, {"antmaze-large-play-v2"}
        )
        self.assertEqual(checkpoints(CONDITIONS["crl-k2"]), {75000: 1000, 150000: 1000})
        self.assertEqual(checkpoints(CONDITIONS["crl-k5"]), {75000: 1000})
        for alg in ("trl", "dcrl"):
            self.assertEqual(
                checkpoints(CONDITIONS[alg + "-k2"]),
                checkpoints(CONDITIONS[alg + "-k5"]),
            )

    def test_scores(self):
        c = CONDITIONS["td3bc"]
        evals = {
            str(s): {"normalized_score": i, "success_rate": 99}
            for i, s in enumerate(checkpoints(c))
        }
        self.assertEqual(score_at(c, evals), 4.5)

    def test_matches_seeds_and_uses_75k(self):
        results = {}
        for name, seed, early, late in [
            ("crl-k2", 0, 20, 70),
            ("crl-k5", 0, 32, 32),
            ("crl-k2", 1, 30, 80),
            ("crl-k5", 2, 44, 44),
        ]:
            evals = {"75000": {"success_rate": early}}
            if name.endswith("2"):
                evals["150000"] = {"success_rate": late}
            results[(name, seed)] = evals
        rows = list(paired_rows(results))
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["seed"], rows[0]["delta_pp"]), (0, 12))

    def test_four_pairs_have_matched_training_and_evaluation(self):
        self.assertEqual(tuple(STUDY_PAIRS), ("crl", "td3bc", "iql", "dcrl"))
        self.assertEqual(len(set(name for pair in STUDY_PAIRS.values() for name in pair)), 8)
        for method, (left, right) in STUDY_PAIRS.items():
            c2, c5 = CONDITIONS[left], CONDITIONS[right]
            self.assertEqual((c2.k, c5.k), (2, 5))
            self.assertEqual((c2.method, c5.method), (method, method))
            self.assertEqual(c2.steps, 75000 if method == "crl" else 1000000)
            self.assertEqual(c2.steps, c5.steps)
            self.assertEqual(checkpoints(c2), checkpoints(c5))


class FourPairReportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.csv_path = self.root / "four_pairs.csv"
        self.output = StringIO()
        for pair in STUDY_PAIRS.values():
            for name in pair:
                self.write_run(name)

    def path(self, name, seed=0):
        return self.root / name / f"seed-{seed}" / "result.json"

    def write_run(self, name, seed=0):
        c = CONDITIONS[name]
        evaluations = {}
        counts = {str(step): n for step, n in checkpoints(c).items()}
        for i, (step, count) in enumerate(counts.items()):
            evaluations[step] = dict(
                episodes=count, seed=eval_seed(seed, int(step), c.method),
                success_rate=40.0 + c.k, normalized_score=80.0 - c.k + i,
            )
        spec = dict(mode="full", condition=name, seed=seed, env=c.env, steps=c.steps,
                    protocol=asdict(c), eval_episodes=counts,
                    data_sha256="1" * 64, code_sha256="2" * 64)
        path = self.path(name, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(spec=spec, evaluations=evaluations)))

    def summary(self, partial=False):
        with redirect_stdout(self.output):
            return summarize(self.root, partial, suite="pairs")

    def rows(self):
        with self.csv_path.open() as stream:
            return {r["method"]: r for r in csv.DictReader(stream)}

    def test_all_pairs_and_metric_window(self):
        self.assertEqual(self.summary(), 0)
        rows = self.rows()
        self.assertEqual(tuple(rows), tuple(STUDY_PAIRS))
        expected = dict(crl=(42, 45), td3bc=(82.5, 79.5), iql=(78, 75), dcrl=(42, 45))
        for method, (k2, k5) in expected.items():
            row = rows[method]
            self.assertEqual(row["seed"], "0")
            self.assertEqual(float(row["k2"]), k2)
            self.assertEqual(float(row["k5"]), k5)
            self.assertEqual(float(row["k5_minus_k2"]), k5 - k2)
            self.assertEqual(row["metric"], CONDITIONS[STUDY_PAIRS[method][0]].metric)
            self.assertIn(f"{method} seed=0", self.output.getvalue())
        td = rows["td3bc"]
        self.assertEqual((td["first_eval_step"], td["last_eval_step"], td["n_checkpoints"],
                          td["episodes_per_checkpoint"]), ("955000", "1000000", "10", "10"))
        self.assertFalse((self.root / "paired_summary.csv").exists())

    def test_missing_seed_zero_does_not_pair_another_seed(self):
        name = STUDY_PAIRS["crl"][1]
        self.write_run(name, seed=1)
        self.path(name).unlink()
        self.assertEqual(self.summary(), 1)
        self.assertFalse(self.csv_path.exists())
        self.assertIn(f"{name}/0", self.output.getvalue())
        self.assertEqual(self.summary(partial=True), 0)
        row = self.rows()["crl"]
        self.assertEqual((row["k2"], row["k5"], row["k5_minus_k2"]), ("42.0", "", ""))

    def test_mixed_provenance_and_invalid_results(self):
        path = self.path(STUDY_PAIRS["iql"][1])
        original = path.read_text()
        for key, value in (("code_sha256", "3" * 64), ("data_sha256", "4" * 64),
                           ("code_sha256", "")):
            with self.subTest(key=key, value=value):
                obj = json.loads(original)
                obj["spec"][key] = value
                path.write_text(json.dumps(obj))
                with self.assertRaisesRegex(ValueError, "Mixed|Missing"):
                    self.summary()
        for key, value in (("normalized_score", float("nan")), ("success_rate", 101),
                           ("seed", 0), ("episodes", 1)):
            with self.subTest(key=key):
                obj = json.loads(original)
                obj["evaluations"]["1000000"][key] = value
                path.write_text(json.dumps(obj))
                with self.assertRaisesRegex(ValueError, "Invalid evaluation"):
                    self.summary()
