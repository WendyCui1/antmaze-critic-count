"""Construct tables from completed seed runs. No performance data is bundled."""

import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import mean, stdev

from protocol import (
    CONDITIONS, LEGACY_CONDITIONS, SEEDS, STUDY_PAIRS, checkpoints, eval_seed, score_at,
)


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


def _write_four_pairs(root, results):
    def fmt(value):
        return "pending" if value is None else format(value, ".6g")

    rows = []
    for method, (left, right) in STUDY_PAIRS.items():
        c = CONDITIONS[left]
        schedule = checkpoints(c)
        scores = [
            score_at(CONDITIONS[name], results[name, 0]) if (name, 0) in results else None
            for name in (left, right)
        ]
        k2, k5 = scores
        delta = k5 - k2 if k2 is not None and k5 is not None else None
        rows.append(dict(method=method, seed=0, steps=c.steps, metric=c.metric,
                         first_eval_step=min(schedule), last_eval_step=max(schedule),
                         n_checkpoints=len(schedule), episodes_per_checkpoint=next(iter(schedule.values())),
                         k2=k2, k5=k5, k5_minus_k2=delta))
        window = (f"{min(schedule)}..{max(schedule)} ({len(schedule)} checkpoints)"
                  if len(schedule) > 1 else str(c.steps))
        print(f"{method} seed=0 steps={c.steps} metric={c.metric} eval={window} "
              f"K2={fmt(k2)} K5={fmt(k5)} K5-K2={fmt(delta)}")
    write_csv(root / "four_pairs.csv", list(rows[0]), rows)


def summarize(root, partial, suite="extended"):
    root = Path(root)
    if suite == "pairs":
        names = [name for pair in STUDY_PAIRS.values() for name in pair]
        requested_seeds = (0,)
    elif suite == "extended":
        names = LEGACY_CONDITIONS
        requested_seeds = SEEDS
    else:
        raise ValueError(f"Unknown reporting suite {suite!r}")
    results, seeds, missing = {}, [], []
    provenance = {}
    for name in names:
        c = CONDITIONS[name]
        for seed in requested_seeds:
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
                ("code", spec.get("code_sha256")),
                (c.env, spec.get("data_sha256")),
            ]:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Missing {tag} hash at {path}")
                if provenance.setdefault(tag, value) != value:
                    raise ValueError(f"Mixed {tag} across runs at {path}")
            ev = obj["evaluations"]
            if set(ev) != set(expected):
                raise ValueError(f"Unexpected evaluation steps at {path}")
            for step, count in expected.items():
                reading = ev[step]
                percentage = reading.get("success_rate")
                normalized = reading.get("normalized_score")
                if (
                    reading.get("episodes") != count
                    or reading.get("seed") != eval_seed(seed, int(step), c.method)
                    or not isinstance(percentage, (float, int))
                    or not 0 <= percentage <= 100
                    or not isinstance(normalized, (float, int))
                    or not math.isfinite(normalized)
                ):
                    raise ValueError(f"Invalid evaluation at {path} step {step}")
            results[name, seed] = ev
            seeds.append(
                dict(condition=name, seed=seed, metric=c.metric, score=score_at(c, ev))
            )
    print(f"Completed {len(results)}/{len(names) * len(requested_seeds)}", flush=True)
    if missing:
        print("Missing: " + ", ".join(missing))
        if not partial:
            return 1
    root.mkdir(parents=True, exist_ok=True)
    if suite == "pairs":
        _write_four_pairs(root, results)
        return 0
    conds = [
        dict(
            condition=n,
            metric=CONDITIONS[n].metric,
            **stats([s["score"] for s in seeds if s["condition"] == n]),
        )
        for n in LEGACY_CONDITIONS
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
