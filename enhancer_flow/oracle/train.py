"""Train the DeepSTARR oracle(s) on real DeepSTARR data.

    python -m enhancer_flow.oracle.train --data_dir ./data_cache --variant 0
    python -m enhancer_flow.oracle.train --data_dir ./data_cache --variant 1  # held-out

Saves params via Orbax to ``{out_dir}/oracle_v{variant}``. The eval harness loads
both: variant 0 + variant 1, and reports on-target/specificity under each.

Smoke test (synthetic, CPU, no download):
    python -m enhancer_flow.oracle.train --smoke
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from orbax.checkpoint import v1 as ocp
from etils import epath
from ..config import Config
from ..tracking import init_tracking
from .deepstarr import (
    DeepSTARROracle, oracle_train_step, build_oracle, pearson_per_task,
)

def _eval_pearson(model: DeepSTARROracle, ds, batch_size: int) -> tuple[float, float]:
    preds, targets = [], []
    for batch in ds.iter_batches(batch_size, shuffle=False, drop_last=False):
        onehot = jnp.asarray(batch["x1"])
        target = jnp.asarray(batch["cond"])
        pred = model(onehot, train=False)
        preds.append(np.asarray(pred))
        targets.append(np.asarray(target))
    return pearson_per_task(np.concatenate(preds), np.concatenate(targets))


def run(data_dir: str, out_dir: str, variant: int, seed: int,
        total_steps: int, batch_size: int, lr: float, smoke: bool,
        use_wandb: bool = False, wandb_project: str = "enhancer-flow") -> None:
    """Train a DeepSTARR oracle on real data (or smoke test)."""
    # loghtweights config to track logs
    track_cfg = Config(
        run_name=f"oracle_v{variant}", out_dir=out_dir, data_dir=data_dir,
        seed=seed, total_steps=total_steps, batch_size=batch_size, lr=lr,
        use_wandb=use_wandb, wandb_project=wandb_project,
        extra={"oracle_variant": variant},
    )
    tracker = init_tracking(track_cfg, smoke=smoke, job_type="oracle")

    if smoke:
        from ..data import ConditionSpec, make_synthetic
        seq_len = 64
        train_ds = make_synthetic(256, seq_len, ConditionSpec("vector", 2), seed)
        val_ds = make_synthetic(256, seq_len, ConditionSpec("vector", 2), seed + 1)
    else:
        from ..data.deepstarr import load_deepstarr
        ds = load_deepstarr(data_dir)
        train_ds, val_ds = ds["train"], ds["val"]
        seq_len = train_ds.seq_len


    model = build_oracle(seq_len, variant=variant, seed=seed)
    scheduler = optax.warmup_cosine_decay_schedule(0.0, lr, 500, max(total_steps, 501), end_value=lr * 0.05)
    optimizer = nnx.Optimizer(
        model,
        optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adamw(scheduler, weight_decay=1e-4),
        ),
        wrt=nnx.Param
    )
    n_params = sum(int(np.prod(p.shape)) for p in jax.tree.leaves(nnx.state(model, nnx.Param)))
    print(f"[oracle v{variant}] {n_params/1e6:.2f}M params, L={seq_len}")

    step, t0, losses = 0, time.time(), []

    while step < total_steps:
        for batch in train_ds.iter_batches(batch_size, shuffle=True, seed=seed + step):
            onehot = jnp.asarray(batch["x1"])
            target = jnp.asarray(batch["cond"])
            loss = oracle_train_step(model, optimizer, onehot, target)
            losses.append(float(loss))
            step += 1
            if step % 100 == 0 or (smoke and step % 10 == 0):
                window = float(np.mean(losses[-100:]))
                print(f"  step {step:>6} | mse {window:.4f}")
                tracker.log({"train/mse": window}, step=step)
            if step >= total_steps:
                break

    dev_r, hk_r = _eval_pearson(model, val_ds, batch_size)
    print(f"[oracle v{variant}] val Pearson  dev={dev_r:.3f}  hk={hk_r:.3f}  "
          f"({time.time()-t0:.1f}s)")
    tracker.summary({"val/pearson_dev": dev_r, "val/pearson_hk": hk_r})
    tracker.finish()

    if not smoke:
        path = (epath.Path(out_dir).absolute() / f"oracle_v{variant}").resolve()
        preservation_policy = ocp.training.preservation_policies.LatestN(n=1)
        with ocp.training.Checkpointer(path, preservation_policy=preservation_policy) as ckptr: # type: ignore[arg-type]
            ckptr.save_checkpointables(0, {"state": nnx.state(model)}, overwrite=True)
        print(f"[oracle v{variant}] saved -> {path}")
    else:
        # DeepSTARR reports ~0.68 (dev) / ~0.74 (hk) on real data; synthetic data
        # is random so we only assert the loop ran and produced finite metrics.
        assert np.isfinite(dev_r) and np.isfinite(hk_r)
        print("[smoke] PASS — oracle trains end-to-end")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./data_cache")
    ap.add_argument("--out_dir", default="./runs")
    ap.add_argument("--variant", type=int, default=0, help="0=main, 1=held-out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total_steps", type=int, default=20000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--use_wandb", action="store_true")
    ap.add_argument("--wandb_project", default="enhancer-flow")
    a = ap.parse_args()

    run(a.data_dir, a.out_dir, a.variant, a.seed, a.total_steps, a.batch_size,
        a.lr, a.smoke, a.use_wandb, a.wandb_project)

if __name__ == "__main__":
    main()