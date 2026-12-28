"""Run one seed of the sampling-budget extension. All paths are shared."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
import fashion
from image_scores import outcome_scores, reassigned


def pool(x):
    n, h, w, channels = x.shape
    return x.reshape(n, h // 2, 2, w // 2, 2, channels).mean((2, 4))


def train_mlp(folder, seed):
    clean = jnp.asarray((fashion.images(folder, "train") - 0.3) * 3)
    params = fashion.init(seed)
    state = fashion.OPT.init(params)
    keys = jax.random.split(jax.random.key(seed + 1000), fashion.UPDATES)
    for i in range(fashion.UPDATES):
        params, state, loss = fashion.step(params, state, clean, keys[i])
        if i == 0 or (i + 1) % 500 == 0:
            print("update", i + 1, "loss", float(loss))
            assert np.isfinite(float(loss))
    return params


def evaluate(test, sample, out):
    n = len(test)
    clean_blocks = pool(test)
    req = clean_blocks + np.random.default_rng(2027).normal(0, 0.15, clean_blocks.shape)
    c = req.reshape(n, -1)
    for steps in (1, 2, 4, 8, 16, 32, 64):
        if (out / f"{steps}.json").exists():
            continue
        rngs = [np.random.default_rng(900 + k) for k in range(8)]
        # Accumulate per-request losses in batches. Keep only block outputs for the shuffle.
        blocks = np.empty((8, n, c.shape[1]), float)
        records = []
        for start in range(0, n, 250):
            ix = slice(start, start + 250)
            y = test[ix].astype(float)
            noises = np.stack([r.normal(size=y.shape).astype(np.float32) for r in rngs])
            draws = sample(req[ix], noises, steps).reshape(noises.shape).astype(float)
            if not np.isfinite(draws).all():
                raise ValueError(f"nonfinite samples for {steps} at {start}")
            if start == 0:
                np.savez_compressed(
                    out / f"examples_{steps}.npz", samples=draws[:, :32], truth=y[:32], request=req[ix][:32]
                )
            b = pool(draws.reshape(-1, *y.shape[1:])).reshape(8, len(y), -1)
            blocks[:, ix, :] = b
            ip, ie, spread = outcome_scores(draws.reshape(8, len(y), -1), y.reshape(len(y), -1))
            bp, be, _ = outcome_scores(b, pool(y).reshape(len(y), -1))
            records.append(np.stack([ip, ie, spread, bp, be], axis=1))
        scores = np.concatenate(records)
        names = ["image_point", "image_energy", "spread", "block_point", "block_energy"]
        stats = dict(zip(names, scores.mean(0).tolist()))
        e = np.abs(blocks - c).mean()
        s = np.mean([reassigned(a, c) for a in blocks])
        stats.update(steps=steps, E=e, S=s, G=s - e)
        np.savez_compressed(
            out / f"rows_{steps}.npz", **dict(zip(names, scores.T)), requests=c, blocks=blocks.astype("f4")
        )
        tmp = out / "summary.tmp"
        tmp.write_text(json.dumps(stats, indent=2, allow_nan=False))
        tmp.replace(out / f"{steps}.json")
        print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["mlp", "fashion", "cifar"])
    p.add_argument("seed", type=int)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    folder = args.root / "data"
    out = args.root / f"{args.model}_{args.seed}"
    out.mkdir(exist_ok=True)
    print(args, jax.devices())
    ckpt = out / "final.msgpack"
    if args.model == "mlp":
        test = fashion.images(folder, "t10k").reshape(-1, 14, 14, 1)
        params = (
            serialization.from_bytes(fashion.init(args.seed), ckpt.read_bytes())
            if ckpt.exists()
            else train_mlp(folder, args.seed)
        )

        def sample(req, z, steps):
            c = jnp.asarray((req.reshape(len(req), -1) - 0.3) * 3, dtype=jnp.float32)
            return fashion.sample(params, jnp.tile(c, (8, 1)), jnp.asarray(z.reshape(-1, 196)), steps)
    else:
        from image_unet import prepare

        params, test, sample = prepare(folder, args.model, args.seed, ckpt)
    if not ckpt.exists():
        tmp = out / "final.tmp"
        tmp.write_bytes(serialization.to_bytes(params))
        tmp.replace(ckpt)
    evaluate(test, sample, out)
