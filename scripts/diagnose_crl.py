"""Probe previously trained AntMaze CRL checkpoints on CPU without any updates."""
import argparse
import csv
import hashlib
import io
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algorithms.torch_agents import create, future_indices
from antmaze_data import load_data, verify_dataset_identity
from evaluate_env import evaluate
from protocol import CONDITIONS, eval_seed


def validate_record(record, name, directory):
    spec = record["spec"]
    expected = CONDITIONS[name]
    if (spec["condition"], spec["env"], spec["protocol"], spec["mode"], spec["steps"],
        spec["seed"], spec["eval_episodes"]) != (
            name, expected.env, asdict(expected), "full", 75000, 0, {"75000": 1000}):
        raise ValueError(f"Unexpected run protocol at {directory}")
    ev = record["evaluations"]["75000"]
    if ev["episodes"] != 1000 or ev["seed"] != eval_seed(0, 75000, "crl"):
        raise ValueError(f"Unexpected evaluation schedule at {directory}")


def select_metrics(text):
    rows = [json.loads(line) for line in text.splitlines()]
    if not rows or rows[-1]["step"] != 75000:
        raise ValueError("Missing terminal training metric")
    return rows[-1]["metrics"]


def audit_artifacts(directory, name):
    record = json.loads((directory / "result.json").read_text())
    validate_record(record, name, directory)
    attempt = directory / record["attempt"]
    if json.loads((attempt / "evaluations.json").read_text()) != record["evaluations"]:
        raise ValueError(f"Conflicting evaluations at {directory}")
    return dict(spec=record["spec"], model=attempt / "model.ckpt", evaluation=record["evaluations"]["75000"],
                last_metrics=select_metrics((attempt / "metrics.jsonl").read_text()))


def from_archive(archive, models):
    records = []
    with ZipFile(archive) as z:
        manifest = json.loads(z.read("manifest.json"))
        def checked(name):
            raw = z.read(name)
            if len(raw) != manifest[name]["bytes"] or hashlib.sha256(raw).hexdigest() != manifest[name]["sha256"]:
                raise ValueError(f"Archive integrity check failed for {name}")
            return raw.decode("utf-8")
        summaries = list(csv.DictReader(io.StringIO(checked("four_pairs.csv"))))
        crl, = [row for row in summaries if row["method"] == "crl" and row["seed"] == "0"]
        for name, model in zip(("crl-k2-75k", "crl-k5"), models):
            record = json.loads(checked(name + "/result.json"))
            validate_record(record, name, archive)
            ev = record["evaluations"]["75000"]
            if float(crl["k" + str(record["spec"]["protocol"]["k"])]) != ev["success_rate"]:
                raise ValueError(f"CSV and result.json disagree for {name}")
            records.append(dict(spec=record["spec"], model=model, evaluation=ev,
                                last_metrics=select_metrics(checked(name + "/metrics.jsonl"))))
    return records


@torch.inference_mode()
def probe(learner, data, rows, future):
    obs = learner.tensor(data.observations[rows])
    action = learner.tensor(data.actions[rows])
    goals = learner.tensor(data.observations[future, :2])
    shuffled = goals.roll(1, 0)
    mean, std = learner.actor(obs, goals)
    mode = mean.tanh()
    other_mode = learner.actor(obs, shuffled)[0].tanh()
    pairs = torch.cat([obs, action], dim=-1)
    heads = []
    for head in learner.critics:
        state_action = head.state_action(pairs)
        gv = head.goal(goals)
        positive = (state_action * gv).sum(dim=-1)
        other = (state_action * gv.roll(1, 0)).sum(dim=-1)
        gap = positive - other
        wins = (gap > 0).float() + 0.5 * (gap == 0).float()
        heads.append(dict(positive_minus_negative_logit=gap.mean().item(),
                          win_vs_shuffled_goal_ties_half=wins.mean().item()))
    return dict(samples=len(rows), critics=heads, actor=dict(
        mean_abs_change_when_goal_shuffled=(mode-other_mode).abs().mean().item(),
        mode_saturation_fraction=(mode.abs() >= 0.99).float().mean().item(),
        data_action_saturation_fraction=(action.abs() >= 0.99).float().mean().item(),
        mean_abs_mode_minus_data_action=(mode-action).abs().mean().item(),
        median_policy_std=std.median().item(),
        bc_loss=-learner.actor.log_prob(mean, std, action).mean().item()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/antmaze-large-play-v2.hdf5"))
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--audit-zip", type=Path, help="Exported crl-audit-records.zip")
    p.add_argument("--models", nargs=2, type=Path, help="K2 and K5 checkpoints for --audit-zip")
    src.add_argument("--results", nargs=2, type=Path,
                   help="Paths to the original K2 and K5 result.json, with sibling attempts directories")
    p.add_argument("--episodes", type=int, default=0, help="Optional number of original rollout seeds to replay")
    p.add_argument("--env-python", default=os.environ.get("ENV_PYTHON", sys.executable))
    args = p.parse_args()
    if not 0 <= args.episodes <= 1000:
        p.error("Expected 0..1000 replay episodes")
    if args.audit_zip:
        if not args.models:
            p.error("--audit-zip requires --models K2_CHECKPOINT K5_CHECKPOINT")
        records = from_archive(args.audit_zip, args.models)
    else:
        if args.models:
            p.error("--models is only for --audit-zip")
        records = []
        for path, name in zip(args.results, ("crl-k2-75k", "crl-k5")):
            if path.name != "result.json":
                p.error(f"Expected a result.json path, got {path}")
            records.append(audit_artifacts(path.parent, name))
    data_digest = verify_dataset_identity(args.data, 2)
    if any(r["spec"]["data_sha256"] != data_digest for r in records):
        p.error("Checkpoint provenance does not match the supplied v2 dataset")
    if records[0]["spec"]["code_sha256"] != records[1]["spec"]["code_sha256"]:
        p.error("K2 and K5 used different training code")
    data = load_data(args.data, 2)
    rng = np.random.default_rng(2701)
    rows = rng.choice(data.crl_valid_indices, 2048, replace=False)
    future = future_indices(rows, data.crl_episode_ends[rows], rng)
    report = {}
    for record in records:
        spec = record["spec"]
        learner = create("crl", spec["protocol"]["k"], spec["seed"], data, "cpu")
        learner.load(record["model"])
        if learner.step != spec["steps"]:
            raise ValueError(f"Wrong checkpoint step for {spec['condition']}")
        row = dict(original=record["evaluation"], last_metrics=record["last_metrics"],
                   offline_probe=probe(learner, data, rows, future))
        if args.episodes:
            row["replay"] = evaluate(learner, spec["env"], args.episodes, record["evaluation"]["seed"],
                                     env_python=args.env_python, collect_distances=True)
        report[spec["condition"]] = row
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
