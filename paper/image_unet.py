"""Conditional two-resolution U-Net for the image budget extension."""

import hashlib
import tarfile

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn, serialization
from fashion import images


class Block(nn.Module):
    width: int

    @nn.compact
    def __call__(self, x, emb):
        skip = x if x.shape[-1] == self.width else nn.Conv(self.width, (1, 1))(x)
        h = nn.Conv(self.width, (3, 3))(nn.silu(nn.GroupNorm(num_groups=8)(x)))
        scale, bias = jnp.split(nn.Dense(2 * self.width)(emb)[:, None, None, :], 2, -1)
        h = nn.GroupNorm(num_groups=8)(h) * (1 + scale) + bias
        return skip + nn.Conv(self.width, (3, 3))(nn.silu(h))


class UNet(nn.Module):
    @nn.compact
    def __call__(self, z, c, t):
        f = t[:, None] * jnp.arange(1, 17)
        emb = nn.Dense(128)(nn.silu(nn.Dense(128)(jnp.concatenate([jnp.sin(f), jnp.cos(f)], -1))))
        up = jax.image.resize(c, z.shape, method="nearest")
        h = nn.Conv(32, (3, 3))(jnp.concatenate([z, up], -1))
        skip = Block(32)(h, emb)
        h = nn.Conv(64, (3, 3), strides=(2, 2))(skip)
        if c.shape[1:3] == z.shape[1:3]:
            c = nn.avg_pool(c, (2, 2), strides=(2, 2))
        h = Block(64)(h + nn.Conv(64, (1, 1))(c), emb)
        h = Block(64)(h, emb)
        h = Block(64)(h, emb)
        h = jax.image.resize(h, (*skip.shape[:-1], 64), method="nearest")
        h = nn.Conv(32, (3, 3))(h)
        h = Block(32)(jnp.concatenate([h, skip], -1), emb)
        return nn.Conv(z.shape[-1], (3, 3))(nn.silu(nn.GroupNorm(num_groups=8)(h)))


def cifar(folder):
    path = folder / "cifar-10-binary.tar.gz"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
    ):
        raise ValueError("Unexpected CIFAR archive")
    with tarfile.open(path, "r:gz") as archive:
        batches = {}
        for entry in archive:
            if entry.name.endswith(".bin"):
                data = np.frombuffer(archive.extractfile(entry).read(), dtype=np.uint8)
                batches[entry.name.split("/")[-1]] = (
                    data.reshape(10000, 3073)[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
                )
    train = np.concatenate([batches[f"data_batch_{i}.bin"] for i in range(1, 6)])
    return train.astype("f4") / 255, batches["test_batch.bin"].astype("f4") / 255


def prepare(folder, model, seed, ckpt, *, inpaint_data=None):
    assert jax.default_backend() == "gpu"
    if model == "svhn":
        train, test = inpaint_data
        if train is None:
            # Initialize the serialization template without loading training data on test jobs.
            if not ckpt.is_file():
                raise FileNotFoundError(ckpt)
            train = np.zeros((1, 32, 32, 3), dtype=np.float32)
    elif model == "fashion":
        train, test = (images(folder, s).reshape(-1, 14, 14, 1) for s in ("train", "t10k"))
    else:
        train, test = cifar(folder)
    center = 0.3 if model == "fashion" else 0.5
    x = jnp.asarray((train - center) * 3)
    n, h, w, d = x.shape
    net = UNet()
    cond = x[:1] if model == "svhn" else x[:1, ::2, ::2]
    params = net.init(jax.random.key(seed), x[:1], cond, jnp.ones(1))
    opt = optax.adam(optax.cosine_decay_schedule(1e-3, 20000))

    @jax.jit
    def step(p, state, key, x):
        row, obs, time, noise = jax.random.split(key, 4)
        y = x[jax.random.randint(row, (128,), 0, n)]
        if model == "svhn":
            c = y.at[:, 8:24, 8:24, :].set(-2.0)
        else:
            c = y.reshape(128, h // 2, 2, w // 2, 2, d).mean((2, 4))
            c = c + 0.45 * jax.random.normal(obs, c.shape)
        t = jax.random.uniform(time, (128,)) * jnp.pi / 2
        angle = t[:, None, None, None]
        z = jnp.cos(angle) * y + jnp.sin(angle) * jax.random.normal(noise, y.shape)

        def loss(v):
            return jnp.mean((net.apply(v, z, c, t) - y) ** 2)

        value, grad = jax.value_and_grad(loss)(p)
        updates, state = opt.update(grad, state)
        return optax.apply_updates(p, updates), state, value

    if ckpt.exists():
        params = serialization.from_bytes(params, ckpt.read_bytes())
    else:
        state = opt.init(params)
        keys = jax.random.split(jax.random.key(seed + 1000), 20000)
        for i in range(20000):
            params, state, loss = step(params, state, keys[i], x)
            if i in (0, 99) or (i + 1) % 500 == 0:
                print("update", i + 1, "loss", float(loss))
                assert np.isfinite(float(loss))

    @jax.jit
    def generate(p, c, z, steps):
        def update(i, z):
            t = (1 - i / steps) * jnp.pi / 2
            u = (1 - (i + 1) / steps) * jnp.pi / 2
            mean = net.apply(p, z, c, jnp.full((len(z),), t))
            eps = (z - jnp.where(i == 0, 0.0, jnp.cos(t)) * mean) / jnp.sin(t)
            return jnp.cos(u) * mean + jnp.sin(u) * eps

        return jax.lax.fori_loop(0, steps, update, z) / 3 + center

    def sample(req, z, steps):
        c = jnp.asarray((req - center) * 3, dtype=jnp.float32)
        return np.stack([np.asarray(generate(params, c, jnp.asarray(draw), steps)) for draw in z])

    return params, test, sample
