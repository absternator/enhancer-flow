from __future__ import annotations

import time
from pathlib import Path

import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from omegaconf import OmegaConf
from typing import Callable
from jaxtyping import Array, Float
from etils import epath

from .config import Config, register_configs
from .data import ConditionSpec, make_synthetic
from .flows import denoising_ce_loss, sample_dirichlet_path
from .models import DenoiserDiT
from .tracking import init_tracking



def build_model(cfg: Config, cond_spec: ConditionSpec, rngs: nnx.Rngs) -> DenoiserDiT:
    return DenoiserDiT(
        seq_len=cfg.seq_len,
        d_model=cfg.d_model,
        n_blocks=cfg.n_blocks,
        n_heads=cfg.n_heads,
        conv_layers=cfg.conv_layers,
        cond_dim=cond_spec.dim,
        is_vector_cond=cond_spec.is_vector,
        num_classes=cond_spec.num_classes,
        rngs=rngs,
    )

def build_optimizer(cfg: Config) -> optax.GradientTransformation:
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=cfg.lr,
        warmup_steps=int(cfg.total_steps * 0.03),
        decay_steps=cfg.total_steps,
        end_value=cfg.lr * 0.05,
    )
    return optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip),
        optax.adamw(schedule, weight_decay=cfg.weight_decay)
    )

def make_train_step(cfg: Config) -> Callable:

    @nnx.jit
    def train_step(model: DenoiserDiT, optimizer: nnx.Optimizer, x1: Float[Array, "B L"], cond: Float[Array, "B C"], rng: Array) :

        # sample a per-example time and a noisy simplex point on the Dirichlet path
        B = x1.shape[0]
        k_t, k_path, k_drop = jax.random.split(rng, 3)
        t = jax.random.uniform(k_t, (B,))
        xt = sample_dirichlet_path(k_path, x1, t)

        # CFG null-token dropout (no-op in Phase 1 if cond_drop_prob handling off)
        if cfg.conditional and cfg.cond_drop_prob > 0.0:
            drop_mask = (jax.random.uniform(k_drop, (B,)) < cfg.cond_drop_prob)
        else:
            drop_mask = None

        def loss_fn(model: DenoiserDiT):
            logits = model(xt, t, cond, cond_drop=drop_mask)
            return denoising_ce_loss(logits, x1)

        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(model, grads)
        return loss

    return train_step

def update_ema(ema_state, current_state, decay: float) :
    return jax.tree.map(lambda e, p: decay * e + (1.0 - decay) * p, ema_state, current_state)


@hydra.main(config_path="../conf", config_name="config", version_base=None)
def main(cfg: Config) -> None:
    print(OmegaConf.to_yaml(cfg))
    tracker = init_tracking(cfg, job_type="train")
    print(f"[config] {cfg.run_name} | dataset={cfg.dataset} | L={cfg.seq_len} "
          f"| d_model={cfg.d_model} | steps={cfg.total_steps}")

    # --- data ---
    if cfg.dataset == "synthetic":
        spec = ConditionSpec(dim=cfg.cond_dim, kind="vector")
        train_ds = make_synthetic(n=512, seq_len=cfg.seq_len, cond_spec=spec, seed=cfg.seed)
    elif cfg.dataset == "deepstarr":
        from .data.deepstarr import load_deepstarr

        ds = load_deepstarr(cfg.data_dir)
        train_ds = ds["train"]
        spec = train_ds.cond_spec
    else:
        raise ValueError(f"Unknown dataset: {cfg.dataset}") # TODO: add flybrain later

    # --- model + optimizer ---
    rngs = nnx.Rngs(params=cfg.seed, dropout=cfg.seed + 1)
    model = build_model(cfg, spec, rngs)
    optimizer = nnx.Optimizer(model, build_optimizer(cfg), wrt=nnx.Param)
    n_params = sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(nnx.state(model, nnx.Param)))
    print(f"[model] {n_params/1e6:.2f}M params")
    tracker.summary({"model/params_millions": n_params / 1e6})

    # EMA of params (essential for FM sample quality)
    ema = jax.tree.map(jnp.copy, nnx.state(model, nnx.Param))

    train_step = make_train_step(cfg)
    key = jax.random.key(cfg.seed)

    # --- training loop ---
    t_start = time.time()
    losses: list[float] = []
    step = 0
    while step < cfg.total_steps:
        for batch in train_ds.iter_batchs(cfg.batch_size, shuffle=True, seed=cfg.seed + step):
            key, sk = jax.random.split(key)
            x1 = batch["x1"].argmax(axis=-1) # ids (B, L)
            cond = batch["cond"]             # (B, C)
            loss = train_step(model, optimizer, x1, cond, sk)
            ema = update_ema(ema, nnx.state(model, nnx.Param), cfg.ema_decay)
            losses.append(float(loss))
            step += 1
            if step % cfg.log_every == 0:
                rate = (step + 1) / (time.time() - t_start)
                window = float(np.mean(losses[-cfg.log_every:]))
                print(f"  step {step:>6} | loss {window:.4f} | {rate:.1f} it/s")
                tracker.log(
                    {"train/loss": window, "throughput/it_per_s": rate},
                    step=step,
                )

    final_loss = float(np.mean(losses[-cfg.log_every:]))
    print(f"[done] final loss {final_loss:.4f} in {time.time()-t_start:.1f}s")
    tracker.summary({"final_loss": final_loss, "wall_seconds": time.time() - t_start})
    if cfg.run_name == "smoke":
        # sanity: loss should have dropped below the uniform-CE baseline (ln 4)
        baseline = float(np.log(4))
        assert final_loss < baseline, f"smoke loss {final_loss} did not beat baseline {baseline}"
        print(f"[smoke] PASS — loss {final_loss:.4f} < uniform baseline {baseline:.4f}")
        tracker.finish()
        return

    # ---- save config + raw + EMA params (sample.py samples from EMA) ----
    from orbax.checkpoint import v1 as ocp
    ckpt_dir = epath.Path(cfg.ckpt_dir).resolve()
    with ocp.training.Checkpointer(
        ckpt_dir,
        preservation_policy=ocp.training.preservation_policies.LatestN(max_checkpoints_to_keep) # type: ignore[arg-type]
        ) as ckptr:
        ckptr.save_checkpointables_async(
            cfg.total_steps,
            {
                "state": nnx.state(model, nnx.Param),
                "ema_state": ema,
            },
            overwrite=True,
        )
    print(f"[ckpt] saved to {ckpt_dir} | ema decay={cfg.ema_decay:.4f}")
    tracker.finish()




if __name__ == "__main__":
    register_configs()
    main() #type: ignore