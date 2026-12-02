"""Construct tables from completed seed runs. No performance data is bundled."""

import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import mean, stdev

from protocol import CONDITIONS, SEEDS, checkpoints, eval_seed, score_at


def paired_rows(results):
    for method in ("crl", "trl", "dcrl"):
        left, right = method + "-k2", method + "-k5"
        for seed in SEEDS:
            if (left, seed) in results and (right, seed) in results:
                a, b = (
                    score_at(CONDITIONS[n], results[n, seed], paired=True)
                    for n in (left, right)
                )
                yield dict(method=method, seed=seed, k2=a, k5=b, delta_pp=b - a)


def write_csv(path, fields, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def stats(scores):
    return dict(
        n=len(scores),
        mean=mean(scores) if scores else None,
        sample_sd=stdev(scores) if len(scores) > 1 else None,
    )


def summarize(root, partial):
    root = Path(root)
    results, seeds, missing = {}, [], []
    provenance = {}
    for name, c in CONDITIONS.items():
        for seed in SEEDS:
            path = root / name / f"seed-{seed}" / "result.json"
            if not path.is_file():
                missing.append(f"{name}/{seed}")
                continue
            obj = json.loads(path.read_text())
            spec = obj["spec"]
            expected = {str(s): n for s, n in checkpoints(c).items()}
            if (
                spec["mode"],
                spec["condition"],
                spec["seed"],
                spec["env"],
                spec["eval_episodes"],
                spec["steps"],
                spec["protocol"],
            ) != ("full", name, seed, c.env, expected, c.steps, asdict(c)):
                raise ValueError(f"Unexpected experiment protocol at {path}")
            for tag, value in [
                ("code", spec["code_sha256"]),
                (c.env, spec["data_sha256"]),
            ]:
                if provenance.setdefault(tag, value) != value:
                    raise ValueError(f"Mixed {tag} across runs at {path}")
            ev = obj["evaluations"]
            for step, count in expected.items():
                if (
                    ev[step]["episodes"] != count
                    or ev[step]["seed"] != eval_seed(seed, int(step), c.method)
                    or not 0 <= ev[step]["success_rate"] <= 100
                    or not math.isfinite(ev[step][c.metric])
                ):
                    raise ValueError(f"Invalid evaluation at {path} step {step}")
            results[name, seed] = ev
            seeds.append(
                dict(condition=name, seed=seed, metric=c.metric, score=score_at(c, ev))
            )
    print(f"Completed {len(results)}/40", flush=True)
    if missing:
        print("Missing: " + ", ".join(missing))
        if not partial:
            return 1
    root.mkdir(parents=True, exist_ok=True)
    conds = [
        dict(
            condition=n,
            metric=c.metric,
            **stats([s["score"] for s in seeds if s["condition"] == n]),
        )
        for n, c in CONDITIONS.items()
    ]
    pairs = list(paired_rows(results))
    diffs = []
    for m in ("crl", "trl", "dcrl"):
        delta = [r["delta_pp"] for r in pairs if r["method"] == m]
        row = dict(method=m, step=75_000 if m == "crl" else 1_000_000, **stats(delta))
        row["ci95_low"] = row["ci95_high"] = None
        if len(delta) == 5:
            half = 2.776445 * row["sample_sd"] / math.sqrt(5)
            row.update(ci95_low=row["mean"] - half, ci95_high=row["mean"] + half)
        diffs.append(row)
        print(f"{m} K5-K2, pairs={len(delta)}: {row['mean']} pp")
    write_csv(root / "seed_scores.csv", ["condition", "seed", "metric", "score"], seeds)
    write_csv(
        root / "conditions.csv",
        ["condition", "metric", "n", "mean", "sample_sd"],
        conds,
    )
    write_csv(
        root / "paired_seeds.csv", ["method", "seed", "k2", "k5", "delta_pp"], pairs
    )
    write_csv(
        root / "paired_summary.csv",
        ["method", "step", "n", "mean", "sample_sd", "ci95_low", "ci95_high"],
        diffs,
    )
    return 0
