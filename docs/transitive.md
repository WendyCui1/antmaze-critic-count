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
