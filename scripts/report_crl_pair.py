#!/usr/bin/env python3
"""Read the two completed seed-0 CRL runs and print endpoint and paired scores."""
import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import CONDITIONS, checkpoints, eval_seed, score_at


def read_result(root, name):
    condition = CONDITIONS[name]
    path = root / "full" / name / "seed-0" / "result.json"
    schedule = {str(step): n for step, n in checkpoints(condition).items()}
    expected = dict(
        condition=name, seed=0, mode="full", env=condition.env,
        steps=condition.steps, protocol=asdict(condition), eval_episodes=schedule,
    )
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        spec = record["spec"]
        for key, value in expected.items():
            if spec[key] != value:
                raise ValueError(f"训练协议字段 {key} 应为 {value!r}")
        hashes = (spec["code_sha256"], spec["data_sha256"])
        if any(not isinstance(value, str) or not value.strip() for value in hashes):
            raise ValueError("缺少代码或数据哈希")
        evaluations = record["evaluations"]
        if set(evaluations) != set(schedule):
            raise ValueError(f"评估步数应为 {list(schedule)}")
        for step, count in schedule.items():
            ev = evaluations[step]
            if ev["episodes"] != count or ev["seed"] != eval_seed(0, int(step), "crl"):
                raise ValueError(f"第 {step} 步的评估回合数或种子错误")
            score = ev[condition.metric]
            if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 100:
                raise ValueError(f"第 {step} 步的成功率须在 0–100 范围内")
        return hashes, score_at(condition, evaluations), score_at(condition, evaluations, paired=True)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ValueError(f"无法读取或验证 {path}（{exc}）") from exc


def main():
    parser = argparse.ArgumentParser(description="对照 seed 0 的两个 CRL 条件与论文表 1。")
    parser.add_argument("runs", type=Path, help="宿主机 runs 目录（包含 full 子目录）")
    args = parser.parse_args()
    try:
        hashes2, final2, paired2 = read_result(args.runs, "crl-k2")
        hashes5, final5, paired5 = read_result(args.runs, "crl-k5")
        if hashes2 != hashes5:
            raise ValueError("K=2 与 K=5 结果的代码或数据哈希不一致")
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")

    print(f"K=2，150,000 步，seed 0 成功率 {final2:.1f}%（论文五种子均值 41.6%）")
    print(f"K=5，75,000 步，seed 0 成功率 {final5:.1f}%（论文五种子均值 48.6%）")
    print(f"75,000 步配对，K=2 为 {paired2:.1f}%，K=5 为 {paired5:.1f}%，"
          f"K=5 减 K=2 为 {paired5 - paired2:+.1f} 个百分点")


if __name__ == "__main__":
    main()
