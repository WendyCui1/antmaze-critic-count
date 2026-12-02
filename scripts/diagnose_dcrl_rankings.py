"""Compare pair-min and five-head-min action rankings in one frozen DCRL checkpoint."""
import argparse
import csv
from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path
import sys

import jax
import numpy as np
from flax import serialization

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algorithms.transitive import _training_config
from antmaze_data import load_data, verify_dataset_identity
from protocol import CONDITIONS
from run import digest_file
from vendor.dcrl.utils.datasets import Dataset, GCDataset
from vendor.dcrl.utils.networks import GCValue


def load_online_critic(checkpoint):
    network = serialization.msgpack_restore(checkpoint.read_bytes())["network"]
    # The author's TrainState starts at 1 before the first gradient update.
    if int(network["step"]) != CONDITIONS["dcrl-k5"].steps + 1:
        raise ValueError(f"Expected a final DCRL checkpoint, got Flax step {network['step']}")
    params = network["params"]["modules_critic"]
    cfg = _training_config("dcrl", 5, small=False)
    model = GCValue(hidden_dims=cfg.value_hidden_dims, layer_norm=cfg.layer_norm, num_ensembles=5)
    example = [np.zeros((1, dim), np.float32) for dim in (29, 2, 8)]
    template = jax.eval_shape(model.init, jax.random.PRNGKey(0), *example)["params"]
    expected, tree = jax.tree_util.tree_flatten(template)
    actual, loaded_tree = jax.tree_util.tree_flatten(params)
    if loaded_tree != tree or any(a.shape != e.shape for a, e in zip(actual, expected)):
        raise ValueError("Checkpoint does not match the production DCRL K=5 XY critic architecture")
    return jax.jit(model.apply), jax.device_put({"params": params})


def sample_actions(data, count, seed, noise_std):
    # Reuse the actor's training distribution without sampling recursive critic batches.
    raw = Dataset.create(freeze=False, rng=np.random.RandomState(seed), **data.compact())
    sampler = GCDataset(raw, _training_config("dcrl", 5, small=False))
    rows = raw.get_random_idxs(count)
    cfg = sampler.config.dataset
    future = sampler.sample_goals(rows, cfg.actor_p_curgoal, cfg.actor_p_trajgoal,
                                  cfg.actor_p_randomgoal, cfg.actor_geom_sample)
    actions = np.clip(raw["actions"][rows], -1 + 1e-5, 1 - 1e-5)
    noise_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    noisy = actions + noise_rng.normal(0, noise_std, size=actions.shape).astype(np.float32)
    return dict(row_ids=rows, goal_ids=future, data_actions=actions,
                perturbed_actions=np.clip(noisy, -1, 1), clipped_components=np.abs(noisy) > 1)


def score_actions(model, observations, sample, batch_size):
    apply, variables = model
    rows, goals = sample["row_ids"], sample["goal_ids"]
    demo, perturbed = [], []
    for start in range(0, len(rows), batch_size):
        chunk = slice(start, start + batch_size)
        obs, xy = observations[rows[chunk]], observations[goals[chunk], :2]
        actions = np.concatenate((sample["data_actions"][chunk], sample["perturbed_actions"][chunk]))
        logits = np.asarray(apply(variables, np.concatenate((obs, obs)), np.concatenate((xy, xy)), actions))
        if logits.shape != (5, 2 * len(obs)):
            raise ValueError(f"Expected five online critic logits per action, got {logits.shape}")
        demo.append(logits[:, :len(obs)])
        perturbed.append(logits[:, len(obs):])
    return np.concatenate(demo, axis=1), np.concatenate(perturbed, axis=1)


def ranking_table(data_logits, perturbed_logits, tie_atol):
    data, perturbed = (np.asarray(scores, np.float64) for scores in (data_logits, perturbed_logits))
    if data.ndim != 2 or data.shape[0] != 5 or data.shape != perturbed.shape or not data.shape[1]:
        raise ValueError("Expected two arrays of shape (5, samples)")
    if not np.isfinite(data).all() or not np.isfinite(perturbed).all():
        raise ValueError("Expected finite online critic logits")

    def ordering(demo, noisy):
        # 0 = perturbed leads, 1 = tie, 2 = data leads.
        margin = demo - noisy
        return np.where(margin > tie_atol, 2, np.where(margin < -tie_atol, 0, 1))

    five_data, five_perturbed = data.min(axis=0), perturbed.min(axis=0)
    after = ordering(five_data, five_perturbed)
    labels = ("perturbed", "tie", "data")
    records = []
    for a, b in combinations(range(5), 2):
        pair_data, pair_perturbed = np.minimum(data[a], data[b]), np.minimum(perturbed[a], perturbed[b])
        before = ordering(pair_data, pair_perturbed)
        counts = np.bincount(3 * before + after, minlength=9).reshape(3, 3)
        record = dict(head_a=a + 1, head_b=b + 1, samples=len(after),
                      pair_data_wins=int(counts[2].sum()), five_data_wins=int(counts[:, 2].sum()),
                      data_drop=float(np.mean(pair_data - five_data)),
                      perturbed_drop=float(np.mean(pair_perturbed - five_perturbed)))
        for i, start in enumerate(labels):
            for j, end in enumerate(labels):
                record[f"{start}_to_{end}"] = int(counts[i, j])
        records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--result", type=Path, help="Original dcrl-k5 result.json, alongside its attempts directory")
    src.add_argument("--checkpoint", type=Path, help="Standalone final DCRL K=5 Flax model.ckpt")
    parser.add_argument("--data", type=Path, default=Path("data/antmaze-large-play-v2.hdf5"))
    parser.add_argument("--out", type=Path, default=Path("runs/dcrl-rankings"))
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=2026, help="Diagnostic sampling seed")
    parser.add_argument("--noise-std", type=float, default=0.10, help="Gaussian std per action coordinate before clipping")
    parser.add_argument("--tie-atol", type=float, default=1e-6, help="Absolute margin in raw logit units counted as a tie")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    if args.samples < 1 or args.batch_size < 1 or not 0 <= args.seed < 2**32:
        parser.error("samples and batch size must be positive; seed must fit uint32")
    if any(not np.isfinite(v) or v < 0 for v in (args.noise_std, args.tie_atol)):
        parser.error("noise std and tie tolerance must be finite and nonnegative")

    data_hash = verify_dataset_identity(args.data, 2)
    checkpoint = args.checkpoint
    spec = None
    if args.result:
        result = json.loads(args.result.read_text())
        spec = result["spec"]
        condition = CONDITIONS["dcrl-k5"]
        if (spec["condition"], spec["protocol"], spec["env"], spec["mode"], spec["steps"],
            spec["data_sha256"]) != ("dcrl-k5", asdict(condition), condition.env, "full",
                                     condition.steps, data_hash):
            parser.error("result.json does not describe the full DCRL K=5 large-play-v2 run")
        checkpoint = args.result.parent / result["attempt"] / "model.ckpt"
    model = load_online_critic(checkpoint)
    data = load_data(args.data, 2)
    sample = sample_actions(data, args.samples, args.seed, args.noise_std)
    demo, noisy = score_actions(model, data.observations, sample, args.batch_size)
    records = ranking_table(demo, noisy, args.tie_atol)
    delta = sample["perturbed_actions"] - sample["data_actions"]
    avg_forward = np.mean([r["perturbed_to_data"] for r in records]) / args.samples
    avg_reverse = np.mean([r["data_to_perturbed"] for r in records]) / args.samples
    summary = dict(condition="dcrl-k5", env=CONDITIONS["dcrl-k5"].env,
                   checkpoint_sha256=digest_file(checkpoint), data_sha256=data_hash,
                   training_seed=spec["seed"] if spec else None, diagnostic_seed=args.seed,
                   samples=args.samples, noise_std=args.noise_std, tie_atol=args.tie_atol,
                   batch_size=args.batch_size, backend=jax.default_backend(),
                   clipped_component_fraction=float(sample["clipped_components"].mean()),
                   unchanged_action_fraction=float(np.all(delta == 0, axis=1).mean()),
                   mean_abs_action_change=float(np.abs(delta).mean()),
                   mean_pair_perturbed_to_data_rate=float(avg_forward),
                   mean_pair_data_to_perturbed_rate=float(avg_reverse))
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "scores.npz", **sample, data_logits=demo, perturbed_logits=noisy)
    with (args.out / "pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("heads   perturbed->data   data->perturbed   data_drop   perturbed_drop")
    for r in records:
        print(f"{r['head_a']},{r['head_b']} {r['perturbed_to_data']:16d} {r['data_to_perturbed']:17d}"
              f" {r['data_drop']:11.5f} {r['perturbed_drop']:16.5f}")
    print(f"Mean strict flip rates over 10 pairs (denominator {args.samples} per pair): "
          f"{avg_forward:.2%} towards data, {avg_reverse:.2%} towards perturbed. Files: {args.out}")


if __name__ == "__main__":
    main()
