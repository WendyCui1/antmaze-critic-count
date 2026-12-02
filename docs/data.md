# AntMaze 数据与评估

所有算法的训练和评估都使用 `antmaze-large-play-v2`。在项目根目录运行以下命令可下载 Berkeley 发布的 HDF5，同时校验文件大小、SHA-256、数组形状及轨迹边界。第二条命令可在离线机器上复查已有文件。脚本把数据来源、许可、哈希及解析统计写入相邻的 `antmaze-large-play-v2.manifest.json`。[D4RL 环境注册](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/locomotion/__init__.py) · [Berkeley 原始 HDF5](https://rail.eecs.berkeley.edu/datasets/offline_rl/ant_maze_v2/Ant_maze_hardest-maze_noisy_multistart_True_multigoal_False_sparse_fixed.hdf5)

```sh
python scripts/prepare_data.py --output-dir data
python scripts/prepare_data.py --output-dir data --verify-only
```

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `antmaze-large-play-v2.hdf5` | 230,880,653 | `6d353df2457829925d7f9d4b0215587469908bd57478ea76f16417cfa944f471` |

数据署名为 Justin Fu、Aviral Kumar、Ofir Nachum、George Tucker 和 Sergey Levine，《D4RL: Datasets for Deep Data-Driven Reinforcement Learning》，2020。数据采用 CC BY 4.0 许可。[论文](https://arxiv.org/abs/2004.07219) · [D4RL 许可说明](https://github.com/Farama-Foundation/D4RL#licenses)

## 一百万行怎样变成训练样本

每行包含 29 维状态、8 维动作、稀疏奖励、`terminals`、`timeouts` 和二维数据收集目标。采集器还保存了该动作执行后的 15 维 `qpos` 和 14 维 `qvel`。逐行将它们与下一行状态对齐，得到 999 个物理重置，全部与 `timeouts` 对齐。每条完整轨迹有 1,001 个状态，最后还有 1 个新轨迹的起始状态。[D4RL 采集器](https://github.com/Farama-Foundation/D4RL/blob/master/scripts/generation/generate_ant_maze_datasets.py#L117-L145)

| 方法 | 可采样的转移 | 终止信号的用途 |
|---|---:|---|
| TD3+BC、IQL | 999,000 | 使用原始奖励和任务终止标记作为算法预处理的输入。12,517 行的 `terminals=True` 对应达到数据收集时的目标，用于控制 TD bootstrap。 |
| CRL | 999,000 | 原实现按 `timeouts` 向 Reverb 写入完整轨迹。每条轨迹最后状态可充当未来目标。 |
| TRL、DCRL | 999,000 | OGBench 紧凑表示的 `terminals` 标记物理轨迹尾行，`valids` 标记有同轨迹后继的行。`oracle_reps` 取状态前两维 XY，供算法采样目标。 |

TD 转移的后继是原始状态数组的下一行。已对全部 999,000 条转移与官方 `d4rl.qlearning_dataset(..., terminate_on_end=False)` 的状态、动作、后继状态、奖励、终止标记逐元素核对。对目标条件算法而言，某行达到当时设定的目标后，采集器仍可能继续同一物理轨迹，因此未来目标采样以物理重置划界。[D4RL 的 Q-learning 转换](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/__init__.py#L91-L125) · [CRL 的 Reverb 装载器](https://github.com/google-research/google-research/blob/master/contrastive_rl/contrastive/distributed_layout.py#L179-L202)

## 真实环境评估

`evaluate_env.evaluate(learner, env_id, episodes, seed, env_python)` 在指定的 Python 解释器下启动经典 Gym/D4RL 子进程。该进程为一次评估持续运行，每批最多 8 个环境。第 `i` 局使用 `seed + i` 设置 Python、NumPy 和 MuJoCo 环境的随机种子；从 D4RL 的 `reset()` 获取初始状态，读取同一环境当前的 `target_goal`。v2 每局重新抽取目标。模型通过 `learner.act(states, goals)` 接收 29 维状态和 2 维目标并返回 8 维动作。[AntMaze 重置实现](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/locomotion/ant.py#L165-L194) · [目标采样](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/locomotion/maze_env.py#L215-L245)

`success_rate` 是至少一次获得正奖励的回合占比乘 100。`normalized_score` 先将每局原始回报交给环境的 `get_normalized_score`，再取均值乘 100。这个稀疏奖励任务在 Ant 到目标的欧氏距离不超过 0.5 时立即成功终止，最长 1,000 步。两项指标在该环境下数值相同。[奖励与终止条件](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/locomotion/goal_reaching_env.py#L33-L46) · [分数归一化](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/offline_env.py)

评估使用项目镜像里的独立解释器。自备 Linux 环境时，经典 D4RL 要求 Python 3.7–3.10、Gym < 0.24 和 `mujoco-py`。Python 3.10、Gym 0.23.1、NumPy < 2、Cython < 3、`mujoco-py==2.1.2.14` 与 MuJoCo 2.1 是本项目的兼容组合。MuJoCo 动态库需位于加载器搜索路径上。训练器的 `--env-python` 指向该环境。运行以下预检可用零动作策略跑完一次真实回合，包含重置、步进、终止和分数归一化。[D4RL Python 依赖](https://github.com/Farama-Foundation/D4RL/blob/master/setup.py#L45-L69) · [mujoco-py 安装](https://github.com/openai/mujoco-py#install-mujoco)

```sh
PYTHONPATH=. ENV_PYTHON=/path/to/legacy/bin/python python docker/check_env.py
```
