"""Execute a small matrix multiplication on each GPU in the requested stack."""
import argparse

import numpy as np


def check_torch(count):
    import torch
    if torch.cuda.device_count() != count:
        raise RuntimeError(f"Expected {count} CUDA devices, found {torch.cuda.device_count()}")
    for i in range(count):
        x = torch.ones((32, 32), device=f"cuda:{i}")
        assert torch.all(x @ x == 32).item()
        print(f"torch device {i}: {torch.cuda.get_device_name(i)}")


def check_jax(count):
    import jax
    import jax.numpy as jnp
    devices = jax.devices("gpu")
    if len(devices) != count:
        raise RuntimeError(f"Expected {count} JAX GPU devices, found {devices}")
    for dev in devices:
        with jax.default_device(dev):
            x = jnp.ones((32, 32))
            result = jax.jit(lambda a: a @ a)(x)
            np.testing.assert_array_equal(np.asarray(result), np.full((32, 32), 32.))
            print(f"jax device {dev.id}: {dev.device_kind}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", choices=("torch", "jax"))
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()
    {"torch": check_torch, "jax": check_jax}[args.framework](args.count)
