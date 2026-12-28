"""Train the small conditional image denoiser in fashion_protocol.md on CPU."""

import argparse
import gzip
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

DIGESTS = {
    "train": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "t10k": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
}
UPDATES = 6000
OPT = optax.adam(optax.cosine_decay_schedule(1e-3, UPDATES))


def pool(x):
    n, width = len(x), int(x.shape[-1] ** 0.5)
    return x.reshape(n, width // 2, 2, width // 2, 2).mean((2, 4)).reshape(n, -1)


def images(folder, split):
    data = (folder / f"{split}-images-idx3-ubyte.gz").read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGESTS[split]:
        raise ValueError(f"Unexpected {split} file")
    pixels = np.frombuffer(gzip.decompress(data), dtype=np.uint8, offset=16).reshape(-1, 784)
    return pool(pixels.astype(np.float32) / 255)


def init(seed):
    dims = [196 + 49 + 2, 256, 256, 256, 196]
    keys = jax.random.split(jax.random.key(seed), len(dims))
    return [(jax.random.normal(k, (i, j)) / np.sqrt(float(i)), jnp.zeros(j)) for k, i, j in zip(keys, dims, dims[1:])]


def predict(params, z, c, a, b):
    h = jnp.concatenate((z, c, a, b), axis=1)
    for w, bias in params[:-1]:
        h = jax.nn.silu(h @ w + bias)
    return h @ params[-1][0] + params[-1][1]


@jax.jit
def step(params, state, clean, key):
    row, obs, time, noise = jax.random.split(key, 4)
    x = clean[jax.random.randint(row, (128,), 0, len(clean))]
    c = pool(x) + 0.45 * jax.random.normal(obs, (128, 49))
    t = jax.random.uniform(time, (128, 1)) * (jnp.pi / 2)
    a, b = jnp.cos(t), jnp.sin(t)
    z = a * x + b * jax.random.normal(noise, x.shape)

    def loss(p):
        return jnp.mean((predict(p, z, c, a, b) - x) ** 2)

    value, grads = jax.value_and_grad(loss)(params)
    updates, state = OPT.update(grads, state)
    return optax.apply_updates(params, updates), state, value


@jax.jit
def denoise(params, z, c, a, b):
    return predict(params, z, c, jnp.full((len(z), 1), a), jnp.full((len(z), 1), b))


def sample(params, c, z, steps):
    angles = np.linspace(np.pi / 2, 0, steps + 1)
    for i, (t, u) in enumerate(zip(angles, angles[1:])):
        a, b = (np.cos(t) if i else 0.0), np.sin(t)
        mean = denoise(params, z, c, a, b)
        z = np.cos(u) * mean + np.sin(u) * (z - a * mean) / b
    return np.asarray(z) / 3 + 0.3


def train(folder, seed):
    # The internal images and requests use the same affine normalization.
    clean = jnp.asarray((images(folder, "train") - 0.3) * 3)
    params = init(seed)
    state = OPT.init(params)
    keys = jax.random.split(jax.random.key(seed + 1000), UPDATES)
    for i in range(UPDATES):
        params, state, loss = step(params, state, clean, keys[i])
        if (i + 1) % 1000 == 0:
            print(seed, i + 1, float(loss), flush=True)
    test = images(folder, "t10k")
    requests = pool(test) + np.random.default_rng(2027).normal(0, 0.15, (len(test), 49))
    c = jnp.asarray((requests - 0.3) * 3, dtype=jnp.float32)
    for steps in (1, 4, 16):
        draws = [
            sample(
                params, c, jnp.asarray(np.random.default_rng(900 + k).normal(size=test.shape), dtype=jnp.float32), steps
            )
            for k in range(8)
        ]
        np.save(folder / f"samples_{seed}_{steps}.npy", draws)
        print(seed, steps, "saved", flush=True)
    np.savez(folder / "targets.npz", clean=test, requests=requests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for seed in (41, 42, 43):
        train(args.folder, seed)
