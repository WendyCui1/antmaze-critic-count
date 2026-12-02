# 在 D4RL AntMaze 上比较 2 和 5 个 critic

默认运行 **CRL+BC、TD3+BC、IQL、DCRL** 四种算法。固定 `antmaze-large-play-v2` 和训练种子 0，每种算法各跑 K=2 和 K=5。8 张 H100 80 GB 各负责一次独立训练。同一算法内，两组使用相同的训练步数、每个 critic 的网络宽深、batch、数据和评估种子。

| GPU（K=2 / K=5） | 算法 | 每组更新步数 | 主读数 |
|---|---|---:|---|
| 0 / 1 | CRL+BC | 75,000 | 终点 1,000 回合的成功率 |
| 2 / 3 | TD3+BC | 1,000,000 | 最后 10 个检查点的平均归一化分数，每点 10 回合 |
| 4 / 5 | IQL | 1,000,000 | 终点 100 回合的平均归一化分数 |
| 6 / 7 | DCRL | 1,000,000 | 终点 100 回合的成功率 |

成功率以百分比表示，归一化分数采用 D4RL 的 `100 × normalized_return`。TD3+BC 在 955,000 到 1,000,000 步之间、每隔 5,000 步评估一次。主结果是同一行内 **K=5 减 K=2** 的差值。

## 运行

已准备好本项目的 Docker 镜像和官方 v2 HDF5 时，在内网 Linux 服务器的仓库根目录执行：

```bash
git pull --ff-only
bash scripts/h100.sh pairs
```

训练容器只读挂载当前仓库的代码，之前构建的 `antmaze-critics:1` 镜像可以继续提供 PyTorch、JAX 和 MuJoCo 依赖。镜像或数据尚未就绪时，先按下节准备。用 `python3 run.py plan` 可在启动训练前核对八个任务。无参执行 `bash scripts/h100.sh` 也会启动这八组。可选的 `bash scripts/h100.sh smoke` 为同八组各做两次小网络更新和一次真实环境评估，独立写入 `runs/pairs/smoke/`。

全部结束后，终端显示四组差值，并写入 **`runs/pairs/full/four_pairs.csv`**。运行 `bash scripts/h100.sh summary` 可重新读取结果。每个种子的模型、原始读数和训练配置位于 `runs/pairs/full/<condition>/seed-0/`，子进程日志位于 `runs/pairs/launch-logs/`。重新启动会识别并跳过同配置已完成的训练，中断的训练在新的尝试目录从头开始。通过 `ANTMAZE_RUNS`、`ANTMAZE_DATA` 可以指定宿主机绝对路径。

## K 在每种算法里的含义

- **CRL+BC** 为每个 critic 分别训练状态–动作编码器和目标编码器。Actor 更新时取 K 个 logits 的最小值。表 1 的两个历史终点分别是 K=2 在 150,000 步、K=5 在 75,000 步；这里两组都在 75,000 步比较。[论文表 1](https://arxiv.org/html/2206.07568#S5.T1) · [原论文训练预算](https://arxiv.org/pdf/2206.07568v1#page=10)
- **TD3+BC** 为 K 个独立 Q 各维护一个目标网络。Bellman 目标取 K 个目标 Q 的最小值。Actor 保留原算法对第一个在线 Q 的优化。[训练实现说明](docs/torch-protocol.md)
- **IQL** 同样有 K 个在线 Q 和相应的目标 Q。取 K 个目标 Q 的最小值拟合单个 V 并计算策略权重，每个在线 Q 继续用 V 构造 TD 目标。[训练实现说明](docs/torch-protocol.md)
- **DCRL** 使用 K 个 XY 目标 critic 及其目标网络，actor 取 K 个 logits 的最小值。两组固定 128 个递归树调度槽和 25 步传播。[DCRL 配置与源代码](docs/transitive.md)

TD3+BC 与 IQL 的 K=5 属于这次新增的消融。一个种子给出一次配对观测；K 同时影响参数数量、计算量和集成估值，若要估计跨种子波动还需额外重复。

## 首次准备镜像与数据

在有网络的 Linux x86_64 机器执行。将镜像、`data/` 和同一提交的仓库转到内网，在训练机执行 `docker load -i antmaze-critics-image.tar.gz` 后即可运行上面的命令。[镜像和 GPU 检查](docs/container.md) · [数据与模拟器](docs/data.md)

```bash
git clone https://github.com/WendyCui1/antmaze-critic-count.git
cd antmaze-critic-count
docker build --platform linux/amd64 -t antmaze-critics:1 .
mkdir -p data
docker run --rm --entrypoint python -v "$PWD/data:/work/data" \
  antmaze-critics:1 scripts/prepare_data.py --output-dir data
docker save antmaze-critics:1 | gzip > antmaze-critics-image.tar.gz
```

## 其他已保留的实验

`bash scripts/h100.sh mini` 运行旧的 CRL 两组论文终点对照。可用 `python3 run.py plan --suite extended` 查看早先的 40 次训练矩阵（含 TRL），用 `bash scripts/h100.sh full` 启动，以 `bash scripts/h100.sh extended-summary` 汇总。八卡四算法实验独立保存于 `runs/pairs/`。
