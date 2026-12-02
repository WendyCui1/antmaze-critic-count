FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV TORCH_PYTHON=/opt/conda/bin/python \
    JAX_PYTHON=/opt/jax/bin/python \
    ENV_PYTHON=/opt/d4rl/bin/python \
    MUJOCO_PY_MUJOCO_PATH=/opt/mujoco210 \
    MUJOCO_PY_FORCE_CPU=1 \
    LD_LIBRARY_PATH=/opt/mujoco210/bin:${LD_LIBRARY_PATH} \
    D4RL_SUPPRESS_IMPORT_ERROR=1 \
    D4RL_DATASET_DIR=/tmp/d4rl-datasets \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN test "$(uname -m)" = x86_64 && \
    apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl git libffi-dev libgl1-mesa-dev libglew-dev \
        libglfw3 libosmesa6-dev patchelf && \
    rm -rf /var/lib/apt/lists/*

# Precompile the CPU simulator in the same absolute path used during offline evaluation.
WORKDIR /tmp
RUN mujoco_release=https://github.com/google-deepmind/mujoco/releases/download/2.1.0 && \
    archive=mujoco210-linux-x86_64.tar.gz && \
    curl --fail --location --retry 4 --output "$archive" "$mujoco_release/$archive" && \
    echo "a436ca2f4144c38b837205635bbd60ffe1162d5b44c87df22232795978d7d012  $archive" | sha256sum --check - && \
    mkdir -p /opt/mujoco210 && tar -xzf "$archive" --strip-components=1 -C /opt/mujoco210 && \
    rm "$archive"

RUN /opt/conda/bin/conda create --yes --prefix /opt/d4rl --override-channels \
        --channel conda-forge python=3.9.21 pip=24.3.1 && \
    /opt/conda/bin/conda clean --all --yes
RUN "$ENV_PYTHON" -m pip install setuptools==65.5.0 wheel==0.38.4 \
        Cython==0.29.37 numpy==1.23.5 h5py==3.12.1 tqdm==4.67.1 \
        glfw==2.8.0 cffi==1.17.1 fasteners==0.19 imageio==2.36.1 && \
    CC=gcc CXX=g++ LDSHARED='gcc -shared' "$ENV_PYTHON" -m pip install --no-build-isolation \
        gym==0.23.1 mujoco-py==2.1.2.14 && \
    "$ENV_PYTHON" -m pip install --no-deps --no-build-isolation \
        'git+https://github.com/Farama-Foundation/D4RL.git@89141a689b0353b0dac3da5cba60da4b1b16254d' && \
    CC=gcc CXX=g++ LDSHARED='gcc -shared' "$ENV_PYTHON" -c 'import mujoco_py, gym, d4rl.locomotion'

RUN "$TORCH_PYTHON" -m pip install numpy==1.26.4 h5py==3.12.1 && \
    "$TORCH_PYTHON" -c 'import torch; assert torch.__version__.split("+")[0] == "2.5.1" and torch.version.cuda == "12.4"' && \
    "$TORCH_PYTHON" -m venv /opt/jax
COPY docker/jax-requirements.txt /tmp/jax-requirements.txt
RUN "$JAX_PYTHON" -m pip install --upgrade pip==24.3.1 && \
    "$JAX_PYTHON" -m pip install --only-binary=:all: -r /tmp/jax-requirements.txt && \
    "$JAX_PYTHON" -m pip check

WORKDIR /work
COPY . /work
RUN PYTHONPATH=/work "$TORCH_PYTHON" docker/check_env.py && \
    "$TORCH_PYTHON" -m unittest discover -s tests -p test_torch_agents.py && \
    JAX_PLATFORMS=cpu "$JAX_PYTHON" -c 'from algorithms.transitive import create; import jax; print(jax.devices())' && \
    mkdir -p /opt/antmaze-manifest && \
    "$TORCH_PYTHON" -m pip freeze > /opt/antmaze-manifest/torch.txt && \
    "$JAX_PYTHON" -m pip freeze > /opt/antmaze-manifest/jax.txt && \
    "$ENV_PYTHON" -m pip freeze > /opt/antmaze-manifest/d4rl.txt

ENTRYPOINT ["python", "run.py"]
