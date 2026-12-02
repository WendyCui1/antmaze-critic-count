# D4RL AntMaze large-play 上的 critic 数量实验

## 小实验：复现论文中 CRL 的两格结果

默认只跑 **CRL+BC、一个任务、一个种子、两次训练**。固定 `antmaze-large-play-v2` 和 seed 0，K=2 训练 150,000 步，K=5 训练 75,000 步。保留原论文的网络大小、batch 及每个评估点 1,000 回合。[CRL 表 1](https://arxiv.org/html/2206.07568#S5.T1) · [训练预算](https://arxiv.org/pdf/2206.07568v1#page=10)

按下文准备镜像和数据后，在仓库根目录执行：

```bash
bash scripts/h100.sh mini
```

默认使用 GPU 0、1 各跑一个条件；单卡运行用 `CRL_GPUS=0 bash scripts/h100.sh mini`，两组会依次执行。已有上版镜像和数据的用户更新仓库即可。宿主机使用 Python 3.9+ 读取结果。

结束时会显示两个比较。**对照论文**时，看 K=2 在 150,000 步和 K=5 在 75,000 步的成功率，论文五个种子的均值分别为 41.6% 和 48.6%。**看 critic 数量的影响**时，取两组在 75,000 步的同种子成功率之差，无需额外训练。一个种子只能给出一次配对观测。

## 扩展实验（40 次训练）

在同一份 D4RL v2 数据上重跑 CRL 表 1 红框中的四个条件，并在 CRL、Transitive RL（TRL）、Divide-and-Conquer RL（DCRL）三个方法内分别比较 K=2 与 K=5。同一方法内以相同步数配对，保持数据、每个 critic 的宽深和评估协议一致。五个相同的训练种子 0–4，共 40 次训练。[CRL 表 1](https://arxiv.org/html/2206.07568#S5.SS5) · [TRL](https://arxiv.org/abs/2510.22512) · [DCRL](https://arxiv.org/abs/2609.02237)

| 条件 | D4RL 版本 | 每个种子的更新步数 | 每个种子的读数 | CRL 表 1 参考值 |
|---|---|---:|---|---:|
| CRL+BC，K=2 | v2 | 150,000 | 75,000 和 150,000 步各评估 1,000 回合 | 41.6 ± 6.0 |
| CRL+BC，K=5 | v2 | 75,000 | 75,000 步评估 1,000 回合 | 48.6 ± 4.4 |
| TD3+BC | v2 | 1,000,000 | 最后 10 个评估点，每点 10 回合，取均值 | 0.2（v0） |
| IQL | v2 | 1,000,000 | 终点评估 100 回合 | 39.6（v0） |
| TRL，K=2 或 5 | v2 | 各 1,000,000 | 各在终点评估 100 回合 | — |
| DCRL，K=2 或 5 | v2 | 各 1,000,000 | 各在终点评估 100 回合 | — |

参考列是论文公布的数字。其中两个 TD 基线来自 v0，实验矩阵内的训练数据、模拟器和评估环境统一为 v2。CRL 两个历史终点相差 75,000 步。看 critic 数量的影响时，取同一种子两组在 **75,000 步** 的成功率相减。TRL 和 DCRL 的 D4RL 迁移实验均在 **1,000,000 步** 做配对。TD3+BC 和 IQL 使用 D4RL 归一化回报 ×100。CRL、TRL、DCRL 使用至少一次达到目标的回合比例 ×100。[CRL 原始训练预算](https://arxiv.org/pdf/2206.07568v1) · [TD3+BC](https://arxiv.org/abs/2106.06860) · [IQL](https://arxiv.org/abs/2110.06169)

K 在 CRL 中计独立的 state-action/goal 编码器对。每个 head 自己学习，actor 逐样本取 K 个分数的最小值。TRL 保留其 AntMaze 配置，对 K 个完整状态 teacher 与 K 个 XY student 分别计算，对 actor 使用 student 的最小值。DCRL 使用 K 个 XY critic。这里预先指定了迁移任务的 100 万步终点；DCRL 原论文在 OGBench 的部分表图取最后三个检查点的平均。批内轨迹片段采样参数在同一方法的 K=2 和 K=5 之间相同。这个设计能估计改变 K 的总效果；扩大 K 同时改变了参数量、单步计算量和最小值聚合的保守程度，三者的贡献无法用这 40 次训练拆开。[Torch 方法](docs/torch-protocol.md) · [TRL 与 DCRL 的实现及差异](docs/transitive.md)

## 联网机器上准备镜像和数据

在有 Docker 的 Linux x86_64 机器执行。正式训练机可全程断网。镜像内包含两个训练框架和独立的历史 D4RL 评估环境，构建时会检查 v2 模拟器。先查看实验矩阵也可直接运行 `python3 run.py plan`。

```bash
git clone https://github.com/WendyCui1/antmaze-critic-count.git
cd antmaze-critic-count
docker build --platform linux/amd64 -t antmaze-critics:1 .
mkdir -p data
docker run --rm --entrypoint python -v "$PWD/data:/work/data" \
  antmaze-critics:1 scripts/prepare_data.py --output-dir data
docker save antmaze-critics:1 | gzip > antmaze-critics-image.tar.gz
```

将镜像归档和整个 `data/` 目录传到内网，内网使用同一提交的仓库。数据脚本校验 Berkeley 原始 v2 HDF5 的 SHA-256，并记录版本、来源及轨迹边界。[数据及评估说明](docs/data.md) · [镜像依赖](docs/container.md)

## 内网运行

载入镜像后，执行小实验入口。

```bash
docker load -i antmaze-critics-image.tar.gz
bash scripts/h100.sh mini
```

如需八卡扩展矩阵，可依次运行 `bash scripts/h100.sh smoke`、`bash scripts/h100.sh full`、`bash scripts/h100.sh summary`。

可用环境变量 `ANTMAZE_DATA`、`ANTMAZE_RUNS` 设置宿主机的绝对目录。扩展矩阵的子进程日志位于 `runs/launch-logs/`。相同代码、数据和协议下重跑会跳过已完成的种子。中断的种子从第 1 步重跑，保留之前尝试的日志。每个成功种子保存最终权重、评估结果、训练指标、配置和数据哈希。

## 读取扩展实验的汇总

- `runs/full/paired_seeds.csv` 给出每个配对种子的 K=2、K=5 和差值（百分点）。这是看某个算法是否稳定受益的原始读数。
- `runs/full/paired_summary.csv` 给出三种算法各自的平均差值、种子间样本标准差及五个配对差值的双侧 95% t 区间。正值表示 K=5 的平均成功率更高。
- `runs/full/conditions.csv` 和 `seed_scores.csv` 给出各条件在预先指定终点的汇总及逐种子成绩，含红框四格。在仓库根目录提前执行 `python3 run.py summary --allow-partial` 可列出缺失的条件和种子。

完整成功率需由 40 次训练、真实模拟器评估产生。CRL、TD3+BC 和 IQL 为 PyTorch 移植；TRL/DCRL 基于作者的 JAX 代码。仓库包含数据、训练及评估路径的回归测试，方法文档列出移植和 D4RL 适配细节。

## 本次发布的验证范围

实际下载的 Berkeley v2 HDF5 包含 1,000,000 行。TD 加载器产生 999,000 条转移，五组数组与官方 `d4rl.qlearning_dataset` 逐元素一致。采集过程中有 12,517 个成功标记和 999 次物理重置；这一区分决定了未来目标和轨迹片段可以跨过哪些行。[数据细节](docs/data.md)

八个条件都在真实 v2 文件上以正式网络宽度和 batch 完成过 CPU 梯度更新。缩小网络后也逐一通过了训练命令、测试用模拟器进程通信和写盘流程。开发机没有 H100 或运行中的 Linux Docker，真实 MuJoCo rollout 和 CUDA 执行的检查分别放在镜像构建步骤和 `scripts/h100.sh smoke`。这些短检查不产生性能结论。
