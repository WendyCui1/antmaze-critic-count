# 在联网 Linux 构建并转入离线 H100 节点

镜像包含三套 Python。训练入口和 PyTorch 2.5.1 使用 `/opt/conda/bin/python`，TRL、DCRL 使用 `/opt/jax/bin/python`，真实 MuJoCo 评估子进程使用 `/opt/d4rl/bin/python`。镜像设置 `TORCH_PYTHON`、`JAX_PYTHON` 和 `ENV_PYTHON` 供调度器选用。D4RL 仿真用 CPU，小批量策略推理和训练可以使用 GPU。

## 联网机器

在仓库根目录运行，下列命令在 Linux x86-64 上生成可传输的镜像文件。构建需要访问 Docker Hub、Ubuntu 软件源、conda-forge、PyPI 和 GitHub。训练数据通过单独的只读目录提供。

```bash
docker build --platform linux/amd64 -t antmaze-critics:1 .
docker run --rm --network none antmaze-critics:1 plan
docker save -o antmaze-critics-1.tar antmaze-critics:1
sha256sum antmaze-critics-1.tar > antmaze-critics-1.tar.sha256
```

构建步骤会通过项目的评估子进程在 `antmaze-large-play-v2` 跑完一条轨迹，实际调用旧版 Gym 的注册、reset、step 和终止处理，核对归一化回报。它还会运行 PyTorch 学习器的 CPU 单测并导入 JAX 实现。镜像内的 `/opt/antmaze-manifest/{torch,jax,d4rl}.txt` 记录本次构建解析出的 Python 包版本。

训练机需从联网机接收镜像 tar、对应的 SHA256 文件和官方 v2 HDF5 数据文件及其配套下载清单。将 HDF5 放入当前目录的 `data/`，保留项目数据脚本生成的 `antmaze-large-play-v2.hdf5` 与 `antmaze-large-play-v2.manifest.json`。

## 离线机器

需要 Linux x86-64、可运行 H100 和 CUDA 12.4 容器的 NVIDIA 驱动、Docker 及 NVIDIA Container Toolkit。先核对传输文件，然后在两个独立 Python 环境中对八张可见 GPU 逐卡执行矩阵乘法。检查需要使用 NVIDIA 整卡设备或等价可见设备配置。[NVIDIA Container Toolkit 安装](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) · [CUDA 12.4.1 发布说明](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-toolkit-release-notes/index.html)

```bash
sha256sum -c antmaze-critics-1.tar.sha256
docker load -i antmaze-critics-1.tar
docker run --rm --network none --gpus all --entrypoint /opt/conda/bin/python \
  antmaze-critics:1 docker/check_gpu.py torch --count 8
docker run --rm --network none --gpus all -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
  --entrypoint /opt/jax/bin/python antmaze-critics:1 docker/check_gpu.py jax --count 8
```

将同一提交的整个仓库转入训练机。脚本把该目录只读挂载到容器的 /src，因此已有本项目镜像时可直接使用更新后的训练代码。在仓库目录中启动 smoke。它用小网络和短训练运行全部八组条件，包含真实环境评估。随后启动四种算法的两组正式训练。运行结果按模式落在 `runs/pairs/` 下。

```bash
bash scripts/h100.sh smoke
bash scripts/h100.sh pairs
bash scripts/h100.sh summary
```

## 软件版本与验证范围

- PyTorch 官方 CUDA 12.4 镜像提供 Torch 2.5.1。JAX 环境安装 jax 0.4.35。官方 PyPI 发行包的 cuda12 extra 固定 jaxlib 0.4.34，镜像使用对应的 0.4.34 原生插件和 CUDA 12.4 运行库，训练子进程使用各自的解释器。[PyTorch 2.5.1 镜像源码](https://github.com/pytorch/pytorch/blob/v2.5.1/Dockerfile) · [JAX 0.4.35 PyPI 发布依赖](https://pypi.org/pypi/jax/0.4.35/json)
- 模拟器采用 MuJoCo 2.1.0 官方 Linux x86-64 二进制，下载时核对发布方的 SHA256。旧环境固定 Python 3.9、Gym 0.23.1、mujoco-py 2.1.2.14、Cython 0.29.37 和官方 D4RL commit `89141a689b0353b0dac3da5cba60da4b1b16254d`。只安装 AntMaze 所需依赖。镜像预编译 OSMesa 版本，运行时在 H100 节点上继续使用同一模拟器二进制。[MuJoCo 发布文件](https://github.com/google-deepmind/mujoco/releases/expanded_assets/2.1.0) · [mujoco-py 构建选择](https://github.com/openai/mujoco-py/blob/v2.1.2.14/mujoco_py/builder.py#L63-L72) · [D4RL 注册源码](https://github.com/Farama-Foundation/D4RL/blob/89141a689b0353b0dac3da5cba60da4b1b16254d/d4rl/locomotion/__init__.py)
- 已在真实 v2 HDF5 上用正式网络大小和批大小，对 CRL 的两种 K、TD3+BC、IQL 分别执行两次 CPU 更新并检查损失有限。已用 uv 为 CPython 3.11 和 x86_64 manylinux_2_35 解析全部 50 个 JAX 依赖，均有兼容 wheel。开发机为 macOS ARM，当前没有运行 Docker daemon 或 H100。镜像能否构建及在 H100 上执行，以实际构建日志和上述 GPU 检查输出为准。
