"""Exercise the host mini launcher without starting a container or a GPU job."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / "scripts" / "h100.sh"


def fake_docker(args):
    log = Path(os.environ["FAKE_DOCKER_LOG"])
    record = log / f"{os.getpid()}.json"
    started = time.monotonic_ns()
    record.write_text(json.dumps({"args": args, "started": started}))
    if "train" not in args:
        return 64
    name = args[args.index("--condition") + 1]
    seed = int(args[args.index("--seed") + 1])
    mode = args[args.index("--mode") + 1] if "--mode" in args else "full"
    if os.environ.get("FAKE_FAILURE") == name:
        return 12

    if os.environ.get("CHECK_PARALLEL"):
        # Neither job can finish unless the other has started.
        deadline = time.monotonic() + 3
        while len(list(log.glob("*.json"))) < 2:
            if time.monotonic() >= deadline:
                return 13
            time.sleep(0.02)
    else:
        time.sleep(0.15)

    mounted = next(arg.split(":")[0] for arg in args if arg.endswith(":/work/runs"))
    folder = Path(mounted) / mode / name / f"seed-{seed}"
    attempt = folder / "attempts" / "fixture"
    attempt.mkdir(parents=True)
    (attempt / "model.ckpt").write_bytes(b"fixture")
    k = int(name[-1])
    steps = 150_000 if k == 2 else 75_000
    scores = {75_000: 40.0, 150_000: 90.0} if k == 2 else {75_000: 48.0}
    spec = dict(condition=name, mode=mode, seed=seed, steps=steps,
                env="antmaze-large-play-v2", data_sha256="d" * 64, code_sha256="c" * 64,
                protocol=dict(method="crl", k=k, steps=steps, version=2),
                eval_episodes={str(s): 1000 for s in scores})
    evaluations = {str(s): dict(success_rate=v, normalized_score=v, episodes=1000,
                                seed=1_000_000 + s) for s, v in scores.items()}
    (folder / "result.json").write_text(json.dumps(dict(
        spec=spec, evaluations=evaluations, attempt="attempts/fixture", elapsed_seconds=1.0)))
    record.write_text(json.dumps({"args": args, "started": started, "ended": time.monotonic_ns()}))
    return 0


class CRLPairLauncherTest(unittest.TestCase):
    def launch(self, *args, single_gpu=False, fail=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docker = root / "docker"
            docker.write_text("#!/bin/sh\nexec " + shlex.join(
                [sys.executable, str(Path(__file__).resolve()), "--fake-docker"]) + ' "$@"\n')
            docker.chmod(0o755)
            log, data, runs = root / "log", root / "data", root / "runs"
            log.mkdir()
            data.mkdir()
            (data / "antmaze-large-play-v2.hdf5").touch()
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"],
                       ANTMAZE_DATA=str(data), ANTMAZE_RUNS=str(runs), FAKE_DOCKER_LOG=str(log))
            env.pop("CRL_GPUS", None)
            if single_gpu:
                env["CRL_GPUS"] = "0"
            elif fail is None:
                env["CHECK_PARALLEL"] = "1"
            if fail:
                env["FAKE_FAILURE"] = fail
            proc = subprocess.run(["bash", str(LAUNCHER), *args], env=env, cwd=root,
                                  capture_output=True, text=True, timeout=12)
            records = [json.loads(p.read_text()) for p in log.glob("*.json")]
            return proc, records

    def assert_jobs(self, records, gpus):
        self.assertEqual(len(records), 2, records)
        actual = {}
        for record in records:
            args = record["args"]
            self.assertEqual(args[0], "run")
            self.assertIn("train", args)
            self.assertEqual(args[args.index("--seed") + 1], "0")
            if "--mode" in args:
                self.assertEqual(args[args.index("--mode") + 1], "full")
            name = args[args.index("--condition") + 1]
            actual[name] = args[args.index("--gpus") + 1]
        self.assertEqual(actual, {"crl-k2": "device=" + gpus[0], "crl-k5": "device=" + gpus[1]})

    def test_default_and_explicit_mini_launch_only_the_crl_pair_in_parallel(self):
        for args in [(), ("mini",)]:
            with self.subTest(args=args):
                proc, records = self.launch(*args)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assert_jobs(records, ("0", "1"))

    def test_one_gpu_runs_the_two_conditions_sequentially(self):
        proc, records = self.launch("mini", single_gpu=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assert_jobs(records, ("0", "0"))
        first, second = sorted(records, key=lambda r: r["started"])
        self.assertLessEqual(first["ended"], second["started"])

    def test_either_training_failure_propagates(self):
        for failed in ["crl-k2", "crl-k5"]:
            with self.subTest(failed=failed):
                proc, records = self.launch("mini", fail=failed)
                self.assertNotEqual(proc.returncode, 0)
                self.assert_jobs(records, ("0", "1"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--fake-docker"]:
        sys.exit(fake_docker(sys.argv[2:]))
    unittest.main()
