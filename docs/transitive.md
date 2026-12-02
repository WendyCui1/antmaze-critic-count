# TRL 与 DCRL 的 AntMaze 对照

四个条件均在 D4RL `antmaze-large-play-v2` 上训练，每个条件运行 100 万次梯度更新。两种算法分别沿用各自原作者在 OGBench AntMaze large 上的配方。将两套配方移到 D4RL 后，评估得到的是新的跨基准实验结果。[TRL 作者的启动命令](https://github.com/aoberai/trl/blob/adfec6f2493146bca268f08feaf571765534cc03/hyperparameters.sh#L11) · [DCRL 作者的启动脚本](https://github.com/yeonsumia/dcrl/blob/3e33d188abc260600fd765e084d95941730fe07c/scripts/train_ogbench.sh)

| 设置 | TRL | DCRL |
|---|---|---|
| Actor、单个 critic 的隐藏层 | 三层，每层 512，LayerNorm | 同左 |
| Batch、Adam 学习率、目标网络更新系数 | 1024、0.0003、0.005 | 同左 |
| 折扣因子、RPG 行为克隆权重 | 0.99、0.7 | 同左 |
| 目标表示 | Teacher 用完整的 29 维目标状态，student 和 actor 使用目标的 XY | Critic 和 actor 都使用目标的 XY |
| Critic 训练目标 | 使用对应 EMA head 计算两个子片段的目标并相乘，expectile 为 0.7，距离重加权指数为 0 | 前段使用停止梯度的在线 head，后段使用对应的 EMA head；另加 25 步传播目标 |
| 子目标采样 | 上游 `GCDataset` 在同一条轨迹内采样 | 128 个独立调度的递归树，中点切分，先训练较短子片段；递归分支 expectile 为 0.5 |

每个状态输入的 critic 有 K 套独立初始化的 MLP 参数。更新 actor 时在 K 个 logits 上逐样本取最小值。两个方法的目标网络按 head 与在线网络对应。DCRL 的树数控制一个 batch 覆盖的递归问题，两个 K 条件都固定为 128。脚本中的 `ensemble_op=mean` 供 FRS 和按分数选择子目标时使用；本实验采用 RPG 和中点切分，其策略梯度使用源码中显式的最小值。评估直接取策略的 mode 并限制在动作范围内。[TRL 的目标和 actor](https://github.com/aoberai/trl/blob/adfec6f2493146bca268f08feaf571765534cc03/agents/trl.py#L32-L136) · [DCRL 的递归目标](https://github.com/yeonsumia/dcrl/blob/3e33d188abc260600fd765e084d95941730fe07c/agents/dcrl_nstep.py#L102-L176) · [DCRL 的 actor](https://github.com/yeonsumia/dcrl/blob/3e33d188abc260600fd765e084d95941730fe07c/agents/dcrl_nstep.py#L402-L445)

TRL 原作者的 AntMaze 命令显式启用 `oracle_distill=True`。DCRL 仓库附带的 TRL 对比脚本省略了这个开关。这里沿用 TRL 原作者的设置，让 teacher 的 K 个预测分别监督对应的 K 个 XY student head，actor 在 K 个 student logits 上取最小值。因此 TRL 的 K 表示每组 ensemble 的大小，实际有 K 个可训练 teacher head 和 K 个可训练 student head，另有 K 个 teacher 的 EMA 副本。DCRL 在这个任务上直接训练 K 个 XY critic，并维护它们的 EMA。

## 源码与适配

`vendor/dcrl/` 随仓库提供两份 agent 源文件和它们直接依赖的四份工具模块，取自 `yeonsumia/dcrl@3e33d188abc260600fd765e084d95941730fe07c`。其中 TRL agent 与 `aoberai/trl@adfec6f2493146bca268f08feaf571765534cc03` 的对应文件具有相同的 Git blob `488b274d01c2d5d7b79bbc98d418c5f468f3ac09`。该目录保留 DCRL、TRL、Horizon Reduction 和 OGBench 的许可证。[DCRL 源码](https://github.com/yeonsumia/dcrl/tree/3e33d188abc260600fd765e084d95941730fe07c) · [TRL 源码](https://github.com/aoberai/trl/tree/adfec6f2493146bca268f08feaf571765534cc03)

本地修改包括包内导入、可配置的 head 数、沿 head 轴的最小值、TRL 训练日志的 loss 均值，以及每个实验独立的 NumPy `RandomState`。同一方法与种子的两个 K 条件共用采样协议，评估不会消耗训练随机数。本实验用数据加载器恢复的轨迹边界来采样，紧凑数据保留终点状态作为候选目标，训练动作按上游加载器的范围裁剪。

运行 `python -m pytest -q tests/test_transitive.py` 可检查两种方法、两种 K 的 CPU 更新。测试用小型网络验证 head 输出形状、策略聚合、轨迹内子目标、确定性动作和 Flax checkpoint 回读。`small=True` 将隐藏层改为两个 32 单元的层，batch 改为 16，DCRL 改用 8 个调度槽。正式设置见 `algorithms/transitive.py`。

## DCRL K=5 动作排序诊断

这次实验使用已训练的 DCRL K=5 模型，只做前向推理。要检验的问题是，改用五个 critic 的最低分后，有多少原本领先的扰动动作排到了数据动作后面，以及反向翻转发生了多少次。

### 任务清单

1. 准备 `antmaze-large-play-v2.hdf5` 和 DCRL K=5 最终权重。保留了原始运行目录时，指定其中的 `result.json`，脚本会找到对应的 `model.ckpt`。
2. 固定诊断种子，从离线数据抽取状态、该状态的数据动作和同轨迹未来目标 XY。每个数据动作加一次独立高斯噪声，并把扰动后的动作裁剪到 [−1, 1]。10 个组合共用这些样本。
3. 用五个在线 critic 对每个样本的两种动作分别打分。在同一模型的五个 head（编号 1 至 5）中枚举全部 10 个二头组合，再比较五头一起取最小值时的排序。
4. 查看每种组合的正向翻转、反向翻转、平局和平均降分，确定方向在多少个组合中一致。

### 内网运行

从仓库根目录执行下面的命令。一次 CPU 运行覆盖全部 10 个组合。

```bash
JAX_PLATFORMS=cpu /opt/jax/bin/python scripts/diagnose_dcrl_rankings.py \
  --result runs/pairs/full/dcrl-k5/seed-0/result.json \
  --data data/antmaze-large-play-v2.hdf5 \
  --out runs/dcrl-rankings
```

只有权重文件时，将 `--result …/result.json` 换成 `--checkpoint /实际目录/model.ckpt`。默认参数为 `--samples 8192 --seed 2026 --noise-std 0.10 --tie-atol 1e-6 --batch-size 512`。其中 `--seed` 控制抽样和扰动，`--noise-std` 是每个动作分量在裁剪前的噪声标准差。

在已有训练镜像的 Linux 宿主机上，也可从仓库根目录运行。沿用训练时的 `ANTMAZE_DATA` 和 `ANTMAZE_RUNS` 路径，报告只写入当前仓库的 `runs/ranking-reports/seed-2026/`。

```bash
mkdir -p runs/ranking-reports
docker run --rm --network none -e JAX_PLATFORMS=cpu \
  --workdir /src --entrypoint /opt/jax/bin/python \
  -v "$PWD:/src:ro" -v "${ANTMAZE_DATA:-$PWD/data}:/data:ro" \
  -v "${ANTMAZE_RUNS:-$PWD/runs}:/trained:ro" -v "$PWD/runs/ranking-reports:/reports" \
  "${ANTMAZE_IMAGE:-antmaze-critics:1}" scripts/diagnose_dcrl_rankings.py \
  --data /data/antmaze-large-play-v2.hdf5 \
  --result /trained/pairs/full/dcrl-k5/seed-0/result.json --out /reports/seed-2026
```

### 怎样读结果

- **`pairs.csv`** 每个二头组合占一行。比较同一状态与目标下的原始 logit，分别计算数据动作的最低分和扰动动作的最低分。差值绝对值在平局容差内记为平局。每行包含从二头到五头的 3×3 转移计数，9 个格子相加等于样本数。`perturbed_to_data` 表示从扰动领先翻为数据领先的次数，`data_to_perturbed` 表示反方向的次数。
- **`data_drop` 和 `perturbed_drop`** 是两种动作各自从二头最低分到五头最低分的平均降幅，单位都是 logit。两者都可以为正。当 `perturbed_drop > data_drop` 时，数据动作相对扰动动作的平均分差增大。结合翻转次数可以看出这点差异是否足以改变排序。
- **`summary.json` 和 `scores.npz`** 分别用于核对运行设置和复查具体样本。后者保存抽样索引和逐头得分，可以定位发生翻转的状态与目标。

如果大多数组合都出现 `perturbed_to_data > data_to_perturbed`，且扰动动作的平均降分更大，就支持“五头取最小值更常压低这类扰动动作”的解释。10 个组合共用同一个 checkpoint 和同一批样本。这个诊断检验排序机制。38% 到 56% 的导航成功率差异还涉及分别训练得到的两个策略。
