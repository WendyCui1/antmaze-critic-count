# CRL、TD3+BC 和 IQL 的训练协议

| 方法 | 数据 | 策略输入 | 隐藏层 | 批大小 | 优化器 |
|---|---|---|---|---:|---|
| CRL+BC，K=2 或 5 | large-play-v2 | 原始状态和目标 XY | 1024、1024 | 1024 | Adam，3e-4 |
| TD3+BC，K=2 或 5 | large-play-v2 | 原始状态 | 256、256 | 256 | Adam，3e-4 |
| IQL，K=2 或 5 | large-play-v2 | 原始状态 | 256、256 | 256 | Adam，3e-4，actor 余弦衰减 |

## CRL 的目标与集成

每个样本抽一个状态动作对，从同一条采集轨迹的严格未来状态中抽目标 XY。距离为 d 的状态抽样权重为 0.99 的 d 次方，按该轨迹当前剩余长度归一化。原实现用 timeout 划分轨迹，途中到达历史奖励目标的 terminal 标记不切断自监督的采集轨迹。每个 critic 有独立的状态动作编码器和目标编码器，各输出 16 维。两者的内积给出批中每一对的 logit，主对角线为正例，其他项为负例。各 head 分别对全部条目计算 sigmoid BCE，再求均值。[原始轨迹导入](https://github.com/google-research/google-research/blob/master/contrastive_rl/contrastive/distributed_layout.py#L179-L202) · [原始目标抽样](https://github.com/google-research/google-research/blob/master/contrastive_rl/contrastive/builder.py#L124-L160) · [训练配置](https://github.com/google-research/google-research/blob/master/contrastive_rl/lp_contrastive.py#L138-L152)

actor 用状态和相同的未来目标构造 tanh 高斯分布。每个样本重参数化抽一个动作，各 head 给该动作打分，取最小 logit。策略最大化 0.95 倍该分数与 0.05 倍数据动作对数似然之和。计算 actor 与 critic 两个梯度时使用同一组更新前的权重。评估执行 tanh(mean)。K 两组按训练种子配对，具有相同的初始 actor、前两个 critic、采样顺序和策略噪声。对于 29 维状态和 8 维动作，可训练总参数量分别为 5,446,736 和 11,968,688。[原始损失](https://github.com/google-research/google-research/blob/master/contrastive_rl/contrastive/learning.py#L173-L274) · [编码器和策略](https://github.com/google-research/google-research/blob/master/contrastive_rl/contrastive/networks.py#L82-L129)

表 1 的早期论文版本对 K=2 训练 150,000 步，对 K=5 训练 75,000 步，每个种子评估 1,000 回合，报告五个训练种子的均值和标准差。以两组共同达到的 75,000 步比较可以固定更新数。每步前向和反向计算量随 K 增长。[早期论文第 5.5 节](https://arxiv.org/pdf/2206.07568v1#page=10)

## TD3+BC 与 IQL

本项目也在 v2 上训练并评估两种 TD 基线，以便所有方法使用同一数据版本。原论文表 1 的两种 TD 基线列引用了 v0 上的历史成绩。v2 修正了 timeout 标记，并在各评估回合重置具体目标坐标，因此应单独标明本项目基线的环境版本。[CRL 表 1 脚注](https://arxiv.org/html/2206.07568#S5.T1) · [D4RL 环境实现](https://github.com/Farama-Foundation/D4RL/blob/89141a689b0353b0dac3da5cba60da4b1b16254d/d4rl/locomotion/ant.py#L165-L188)

TD3+BC 和 IQL 的论文基线均采用双 Q。K=5 是本项目对这两种算法增设的消融条件。各组有一个 actor、K 个参数独立的在线 Q，以及一一对应的 K 个目标 Q。两个 K 的配对实验使用相同的初始 actor、前两个 Q、训练样本顺序，IQL 还共享初始 V，TD3+BC 还共享目标动作噪声序列。每个在线 Q 单独计算批内平均的均方误差，总 critic 损失为 K 项之和，因此单个 Q 的梯度系数保持一致。

TD3+BC 直接使用原始稀疏奖励和未标准化的状态。每步更新 K 个 Q，计算 Bellman 目标时对目标 actor 的动作加入标准差 0.2、截断幅度 0.5 的噪声，并逐样本取 K 个目标 Q 的最小值。每两步更新一次 actor，并以系数 0.005 软更新目标 actor 与全部目标 Q。actor 的 Q 项使用第一个在线 critic，权重为 2.5 除以该批动作对应的平均绝对 Q，BC 项为数据动作均方误差。[原论文附录 C.1](https://arxiv.org/pdf/2106.06860#page=17) · [TD3+BC 训练代码](https://github.com/sfujim/TD3_BC/blob/main/TD3_BC.py#L96-L139)

IQL 使用 r−1，将数据动作夹到绝对值 1−1e−5 的范围内。两组各有一个 V。先以 K 个目标 Q 的逐样本最小值为回归目标，用 expectile 0.9 更新 V。优势 A 由同一个最小 Q 减去更新后的 V(s) 得到。actor 用优势加权最大似然，权重为 exp(10A)，上限 100。动作密度为以 tanh(mean 网络输出) 为均值的高斯，log std 为与状态无关的可训练向量。actor 学习率在 1,000,000 步内余弦衰减至零。在线 Q 学习目标使用新 V 和折扣 0.99。目标 Q 的软更新系数为 0.005。两种 TD 基线均以真实 terminal 控制未来回报的自举。[IQL 配置](https://github.com/ikostrikov/implicit_q_learning/blob/master/configs/antmaze_config.py) · [更新顺序与策略分布](https://github.com/ikostrikov/implicit_q_learning/blob/master/learner.py#L23-L95) · [数据预处理](https://github.com/ikostrikov/implicit_q_learning/blob/master/dataset_utils.py#L65-L92) · [奖励处理](https://github.com/ikostrikov/implicit_q_learning/blob/master/train_offline.py#L62-L69)

## 移植与数值差异

CRL 和 IQL 从 JAX 移植到 PyTorch，初始化种子、浮点运算和优化器实现会产生数值差异。CRL 的策略与 critic 优化器使用 Adam eps=1e-7。较早提交 fbd250c 使用了 PyTorch 默认值 1e-8，已有权重保留其实际训练历史。[作者的优化器参数](https://github.com/google-research/google-research/blob/3f50d68e50ea49b01f476b4ff77fa473168a9dd7/contrastive_rl/contrastive/builder.py#L67-L72)

CRL 采用 NumPy 按有效行有放回抽样，原始 Reverb 使用按轨迹随机偏移与交错组成批次，连续批次间的相关性会有所不同。K=5 是对已公开 twin 分支的推广。actor 仅计算同索引的内积，等价于完整 logit 矩阵的对角线。BC 在 ±0.999 边界使用 Acme 的尾部概率密度，极远尾部使用正态分布渐近展开。TD3+BC 对 actor 的绝对 Q 分母设 1e−8 的下限。[Acme 边界对数似然](https://github.com/google-deepmind/acme/blob/master/acme/jax/networks/distributional.py#L165-L203)

从仓库根目录运行 CPU 回归检查。小配置采用 32 宽隐藏层和大小为 16 的批，仅用于验证代码路径。

```bash
python -m unittest discover -s tests -p test_torch_agents.py -v
```

## 已保存的 CRL 模型诊断

在有该项目 PyTorch 依赖和原始 v2 数据的环境中，可以直接检查两个 75,000 步的正式模型。命令只执行前向推理，输出包含原评估、最后一次训练指标、各 critic 的目标区分能力和 actor 的动作统计。若两个模型的原始结果目录都可访问，执行：

```bash
python scripts/diagnose_crl.py --data data/antmaze-large-play-v2.hdf5 \
  --results runs/pairs/full/crl-k2-75k/seed-0/result.json runs/pairs/full/crl-k5/seed-0/result.json
```

也可以提供导出的审计 ZIP 与两个模型，按 K=2、K=5 的顺序传入：

```bash
python scripts/diagnose_crl.py --data data/antmaze-large-play-v2.hdf5 \
  --audit-zip crl-audit-records.zip --models k2.ckpt k5.ckpt
```

两组共用从训练数据独立抽取的 2,048 个状态、数据动作和轨迹内未来目标。每个 critic 的 `win_vs_shuffled_goal_ties_half` 表示真实未来目标的分数超过错配目标的样本比例，平局计半。actor 的 `mean_abs_change_when_goal_shuffled` 衡量固定状态、只轮换目标时动作会变化多少。`mode_saturation_fraction` 为评估动作分量中绝对值至少 0.99 的比例，同时给出数据动作的对应比例。这些统计适用于定位异常，单项读数不能确定导航失败的原因。

要复查真实策略轨迹，在任一命令后添加 `--episodes 20 --env-python /opt/d4rl/bin/python`，使用原评估种子的前 20 个回合。输出包含逐回合的起始、最接近和终止时的目标 XY 欧氏距离。可达的迷宫路线可能绕路，XY 距离只是辅助观测。无需更新参数或分配 GPU。
