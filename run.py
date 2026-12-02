#!/usr/bin/env python3
"""Plan, run, dispatch and summarize the eight-condition experiment."""

import argparse
from dataclasses import asdict
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from protocol import CONDITIONS, LEGACY_CONDITIONS, SEEDS, STUDY_PAIRS, checkpoints, eval_seed
from report import summarize

HERE = Path(__file__).resolve().parent


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def code_hash():
    files = [
        HERE / n
        for n in ("run.py", "protocol.py", "evaluate_env.py", "antmaze_data.py")
    ]
    for directory in ("algorithms", "vendor"):
        files.extend((HERE / directory).rglob("*.py"))
    h = hashlib.sha256()
    for path in sorted(files):
        h.update(
            str(path.relative_to(HERE)).encode() + b"\0" + digest_file(path).encode()
        )
    return h.hexdigest()


def put_json(path, value):
    tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run_training(args):
    from antmaze_data import load_data, verify_dataset_identity
    from evaluate_env import evaluate

    c = CONDITIONS[args.condition]
    small = args.mode == "smoke"
    steps = 2 if small else c.steps
    schedule = {steps: 1} if small else checkpoints(c)
    data_path = args.data_dir / (c.env + ".hdf5")
    data_hash = verify_dataset_identity(data_path, c.version)
    spec = dict(
        condition=args.condition,
        seed=args.seed,
        mode=args.mode,
        env=c.env,
        protocol=asdict(c),
        steps=steps,
        data_sha256=data_hash,
        eval_episodes={str(k): v for k, v in schedule.items()},
        code_sha256=code_hash(),
    )
    folder = args.output / args.mode / args.condition / f"seed-{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "train.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Already running: {folder}") from None
        result_file = folder / "result.json"
        if result_file.exists():
            result = json.loads(result_file.read_text())
            if result["spec"] != spec:
                raise RuntimeError(
                    f"Existing result has different source/data/protocol. Select another --output: {folder}"
                )
            model = folder / result["attempt"] / "model.ckpt"
            if not model.is_file() or model.stat().st_size == 0:
                raise FileNotFoundError(
                    f"Completed run is missing its saved weights: {model}"
                )
            print(f"Already complete: {folder}")
            return
        attempt = folder / "attempts" / uuid.uuid4().hex
        attempt.mkdir(parents=True)
        packages = {}
        for name in (
            "torch",
            "numpy",
            "h5py",
            "jax",
            "jaxlib",
            "flax",
            "optax",
            "distrax",
        ):
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass
        put_json(
            attempt / "config.json",
            dict(
                spec=spec,
                packages=packages,
                python=sys.version,
                device=args.device,
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                env_python=args.env_python,
                data_file=str(data_path.resolve()),
            ),
        )
        data = load_data(data_path, c.version)
        if c.backend == "torch":
            from algorithms.torch_agents import create
        else:
            from algorithms.transitive import create
        learner = create(c.method, c.k, args.seed, data, args.device, small=small)
        evaluations = {}
        start = time.monotonic()
        with (attempt / "metrics.jsonl").open("a", buffering=1) as log:
            for step in range(1, steps + 1):
                metrics = learner.update()
                if not all(math.isfinite(x) for x in metrics.values()):
                    raise FloatingPointError(
                        f"Non-finite training metric at step {step}: {metrics}"
                    )
                if step == 1 or step % 1000 == 0 or step in schedule:
                    log.write(
                        json.dumps(
                            dict(
                                step=step,
                                seconds=time.monotonic() - start,
                                metrics=metrics,
                            )
                        )
                        + "\n"
                    )
                if step in schedule:
                    evaluation = evaluate(
                        learner,
                        c.env,
                        schedule[step],
                        eval_seed(args.seed, step, c.method),
                        env_python=args.env_python,
                    )
                    if (
                        not 0 <= evaluation["success_rate"] <= 100
                        or evaluation["episodes"] != schedule[step]
                        or not all(
                            math.isfinite(evaluation[key])
                            for key in ("success_rate", "normalized_score")
                        )
                    ):
                        raise ValueError(
                            f"Invalid evaluation at step {step}: {evaluation}"
                        )
                    evaluations[str(step)] = evaluation
                    put_json(attempt / "evaluations.json", evaluations)
                    print(
                        f"{args.condition} seed {args.seed} step {step} {evaluation}",
                        flush=True,
                    )
        learner.save(attempt / "model.ckpt")
        put_json(
            result_file,
            dict(
                spec=spec,
                evaluations=evaluations,
                attempt=str(attempt.relative_to(folder)),
                elapsed_seconds=time.monotonic() - start,
            ),
        )


def all_jobs(seeds=None, suite="pairs"):
    if suite == "pairs":
        if seeds is not None and tuple(seeds) != (0,):
            raise ValueError("The paired study uses seed 0")
        return [(name, 0) for pair in STUDY_PAIRS.values() for name in pair]
    if suite != "extended":
        raise ValueError(f"Unknown suite: {suite}")
    selected = SEEDS if seeds is None else seeds
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate training seeds")
    return [(name, seed) for seed in selected for name in LEGACY_CONDITIONS]


def suite_output(root, suite):
    return root / "pairs" if suite == "pairs" else root


def dispatch(args):
    gpus = args.gpus.split(",")
    if any(not gpu.isdigit() for gpu in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError("--gpus requires comma-separated, unique GPU ordinals")
    planned = all_jobs(args.seeds, args.suite)
    output = suite_output(args.output, args.suite)
    for filename in {CONDITIONS[name].env + ".hdf5" for name, _ in planned}:
        if not (args.data_dir / filename).is_file():
            raise FileNotFoundError(args.data_dir / filename)
    jobs = iter(planned)
    running = {}
    failures = []
    logs = output / "launch-logs" / uuid.uuid4().hex
    logs.mkdir(parents=True)

    def stop(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        while True:
            for gpu in gpus:
                if gpu in running:
                    proc, key = running[gpu]
                    status = proc.poll()
                    if status is None:
                        continue
                    del running[gpu]
                    if status != 0:
                        failures.append(key)
                        print(f"FAILED {key}. See {logs}/{key}.log", flush=True)
                job = next(jobs, None)
                if job is None:
                    continue
                name, seed = job
                key = f"{name}-seed-{seed}"
                python = (
                    args.jax_python
                    if CONDITIONS[name].backend == "jax"
                    else args.torch_python
                )
                cmd = [
                    python,
                    str(HERE / "run.py"),
                    "train",
                    "--condition",
                    name,
                    "--seed",
                    str(seed),
                    "--mode",
                    args.mode,
                    "--device",
                    "cuda",
                    "--data-dir",
                    str(args.data_dir),
                    "--output",
                    str(output),
                    "--env-python",
                    args.env_python,
                ]
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=gpu,
                    XLA_PYTHON_CLIENT_PREALLOCATE="false",
                    PYTHONUNBUFFERED="1",
                )
                env.setdefault("OMP_NUM_THREADS", "1")
                env.setdefault("OPENBLAS_NUM_THREADS", "1")
                with (logs / (key + ".log")).open("w") as log:
                    running[gpu] = (
                        subprocess.Popen(
                            cmd,
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        ),
                        key,
                    )
                print(f"GPU {gpu} -> {key}", flush=True)
            if not running:
                break
            time.sleep(1)
    finally:
        signal.signal(signal.SIGTERM, previous)
        for proc, _ in running.values():
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for proc, _ in running.values():
            proc.wait()
    if failures:
        print(f"{len(failures)} failed runs. Logs: {logs}", file=sys.stderr)
    return int(bool(failures))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    plan = subs.add_parser("plan")
    train = subs.add_parser("train")
    train.add_argument("--condition", choices=CONDITIONS, required=True)
    train.add_argument("--seed", type=int, choices=SEEDS, required=True)
    train.add_argument("--device", default="cuda")
    launch = subs.add_parser("launch")
    launch.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    launch.add_argument("--seeds", nargs="+", type=int, choices=SEEDS)
    for framework in ("torch", "jax"):
        launch.add_argument(
            "--" + framework + "-python",
            default=os.environ.get(framework.upper() + "_PYTHON", sys.executable),
        )
    for p in (launch, train):
        p.add_argument("--mode", choices=["full", "smoke"], default="full")
        p.add_argument("--data-dir", type=Path, default=Path("data"))
        p.add_argument(
            "--env-python", default=os.environ.get("ENV_PYTHON", sys.executable)
        )
        p.add_argument("--output", type=Path, default=Path("runs"))
    report = subs.add_parser("summary")
    report.add_argument("--output", type=Path, default=Path("runs"))
    report.add_argument("--allow-partial", action="store_true")
    for p in (plan, launch, report):
        p.add_argument("--suite", choices=("pairs", "extended"), default="pairs")
    args = parser.parse_args(argv)
    if args.command == "train":
        run_training(args)
    elif args.command == "launch":
        status = dispatch(args)
        if status == 0 and args.suite == "pairs" and args.mode == "full":
            return summarize(suite_output(args.output, args.suite) / "full", False, suite=args.suite)
        return status
    elif args.command == "summary":
        return summarize(suite_output(args.output, args.suite) / "full", args.allow_partial, suite=args.suite)
    else:
        print("condition\tseed\tenvironment\tcritics\tupdates\teval_step:episodes")
        for name, seed in all_jobs(suite=args.suite):
            c = CONDITIONS[name]
            ev = ",".join(f"{s}:{e}" for s, e in checkpoints(c).items())
            print(f"{name}\t{seed}\t{c.env}\t{c.k}\t{c.steps}\t{ev}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
