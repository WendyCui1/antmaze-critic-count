import unittest
from protocol import CONDITIONS, SEEDS, checkpoints, score_at
from report import paired_rows


class ProtocolTest(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(
            len({(name, seed) for name in CONDITIONS for seed in SEEDS}), 40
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
