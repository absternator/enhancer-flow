"""Train the Phase 3 baselines on identical data/splits (fairness, plan section 7).

One entry point, three methods — all share the data pipeline and (for diffusion /
discrete-FM) the SAME DiT denoiser, so any quality gap reflects the generative
*process*, not the architecture or data.

    python -m enhancer_flow.train_baseline +experiment=phase3_baseline mode=ar
    python -m enhancer_flow.train_baseline +experiment=phase3_baseline mode=diffusion
    python -m enhancer_flow.train_baseline +experiment=phase3_baseline mode=dfm

Smoke (synthetic, CPU, no wandb):
    python -m enhancer_flow.train_baseline +experiment=smoke mode=ar
    python -m enhancer_flow.train_baseline +experiment=smoke mode=diffusion
    python -m enhancer_flow.train_baseline +experiment=smoke mode=dfm
"""

from __future__ import annotations

import time

import hydra
import jax
import jax.numpy as jnp
import numpy as np
from etils import epath
from flax import nnx
from orbax.checkpoint import v1 as ocp
import logging
from .config import Config, register_configs
from .flows import discrete_diffusion as dd
from .flows import discrete_fm as dfm
from .models import ARTransformer, DenoiserDiT, ar_loss
from .tracking import init_tracking
from .training import build_optimizer, update_ema
from omegaconf import OmegaConf


log = logging.getLogger(__name__)
# Orbax checkpointing logs verbosely via the absl logger; silence INFO-level noise.
logging.getLogger("absl").setLevel(logging.WARNING)

def _data(cfg: Config, smoke: bool):
    if smoke or cfg.dataset == "synthetic":
        from .data import ConditionSpec, make_synthetic
        return make_synthetic(512, cfg.seq_len, ConditionSpec("vector", 2), cfg.seed)
    from .data.deepstarr import load_deepstarr
    return load_deepstarr(cfg.data_dir)["train"]


def _make_step(method: str, cfg: Config):
    if method == "ar":
        @nnx.jit
        def step(model, opt, x1_ids, cond, key):
            def loss_fn(m):
                return ar_loss(m(x1_ids, cond), x1_ids)
            loss, grads = nnx.value_and_grad(loss_fn)(model)
            opt.update(model, grads)
            return loss
        return step

    if method == "diffusion":
        @nnx.jit
        def step(model, opt, x1_ids, cond, key):
            b = x1_ids.shape[0]
            kt, kc = jax.random.split(key)
            t = jax.random.uniform(kt, (b,))
            corrupted, mask = dd.corrupt(kc, x1_ids, t)
            def loss_fn(m):
                logits = m(dd.to_input_onehot(corrupted), t, cond)
                return dd.diffusion_loss(logits, x1_ids, mask)
            loss, grads = nnx.value_and_grad(loss_fn)(model)
            opt.update(model, grads)
            return loss
        return step

    if method == "dfm":
        @nnx.jit
        def step(model, opt, x1_ids, cond, key):
            b = x1_ids.shape[0]
            kt, kc = jax.random.split(key)
            t = jax.random.uniform(kt, (b,))
            xt, masked = dfm.corrupt_masked(kc, x1_ids, t)
            def loss_fn(m):
                logits = m(dfm.to_input_onehot(xt), t, cond)
                return dfm.dfm_loss(logits, x1_ids, masked)
            loss, grads = nnx.value_and_grad(loss_fn)(model)
            opt.update(model, grads)
            return loss
        return step

    raise ValueError(f"unknown method {method}")


def build_baseline(method: str, cfg: Config):
    if method not in ("ar", "dfm", "diffusion"):
        raise ValueError(f"Invalid baseline {method}")
    if method == "ar":
        model = ARTransformer(seq_len=cfg.seq_len, d_model=cfg.d_model,
                              n_blocks=cfg.n_blocks, n_heads=cfg.n_heads, cond_dim=cfg.cond_dim, rngs=nnx.Rngs(cfg.seed))
    else:
        model = DenoiserDiT(seq_len=cfg.seq_len, d_model=cfg.d_model, n_blocks=cfg.n_blocks,
                            n_heads=cfg.n_heads, conv_layers=cfg.conv_layers, cond_dim=cfg.cond_dim,
                            time_embed="sinusoidal", rngs=nnx.Rngs(cfg.seed))

    return model


def run(method: str, cfg: Config) -> None:
    smoke = cfg.run_name == "smoke"
    if smoke:
        cfg.seq_len, cfg.d_model, cfg.n_blocks, cfg.n_heads = 64, 64, 2, 4
        cfg.batch_size, cfg.total_steps = 16, 20
    cfg.run_name = f"{cfg.run_name}_{method}"
    tracker = init_tracking(cfg, smoke=smoke, job_type=f"baseline_{method}")

    train_ds = _data(cfg, smoke)
    model = build_baseline(method, cfg)
    opt = nnx.Optimizer(model, build_optimizer(cfg), wrt=nnx.Param)
    ema_state = jax.tree.map(jnp.copy, nnx.state(model, nnx.Param))
    step_fn = _make_step(method, cfg)
    n_params = sum(int(p.size) for p in jax.tree.leaves(nnx.state(model, nnx.Param)))
    print(f"[baseline:{method}] {n_params/1e6:.2f}M params, L={cfg.seq_len}")

    key, step, t0, losses = jax.random.key(cfg.seed), 0, time.time(), []
    while step < cfg.total_steps:
        for batch in train_ds.iter_batches(cfg.batch_size, seed=cfg.seed + step):
            x1_ids = jnp.asarray(batch["x1"]).argmax(-1)
            cond = jnp.asarray(batch["cond"])
            key, sk = jax.random.split(key)
            loss = step_fn(model, opt, x1_ids, cond, sk)
            ema_state = update_ema(ema_state, nnx.state(model, nnx.Param), cfg.ema_decay)
            losses.append(float(loss))
            step += 1
            if step % cfg.log_every == 0 or (smoke and step % 5 == 0):
                window = float(np.mean(losses[-cfg.log_every:]))
                print(f"  step {step:>6} | loss {window:.4f}")
                tracker.log({f"train/{method}_loss": window}, step=step)
            if step >= cfg.total_steps:
                break

    final = float(np.mean(losses[-5:]))
    print(f"[done:{method}] final loss {final:.4f} in {time.time()-t0:.1f}s")
    tracker.summary({"final_loss": final, "wall_seconds": time.time() - t0})
    tracker.finish()
    if not smoke:
        path = (epath.Path(cfg.out_dir).absolute() / cfg.run_name).resolve()
        preservation_policy = ocp.training.preservation_policies.LatestN(n=1)
        with ocp.training.Checkpointer(path, preservation_policy=preservation_policy) as ckptr:  # type: ignore[arg-type]
            ckptr.save_checkpointables(
                cfg.total_steps,
                {"state": nnx.state(model, nnx.Param), "ema_state": ema_state},
                overwrite=True,
            )
        (path / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
        print(f"[baseline:{method}] saved -> {path}")
    else:
        assert np.isfinite(final) and final < float(np.log(4)) + 0.5
        print(f"[smoke] PASS — {method} baseline trains end-to-end")


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: Config) -> None:
    print(OmegaConf.to_yaml(cfg))
    print(
        f"[config] {cfg.run_name} | dataset={cfg.dataset} | L={cfg.seq_len} "
        f"| d_model={cfg.d_model} | steps={cfg.total_steps}"
    )
    method = cfg.mode
    if method not in ("ar", "diffusion", "dfm"):
        raise SystemExit(f"mode must be ar|diffusion|dfm, got {method!r}")
    run(method, cfg)


if __name__ == "__main__":
    register_configs()
    main()

