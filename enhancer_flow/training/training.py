from __future__ import annotations

import jax
import jax.numpy as jnp
import optax
from flax import nnx
from typing import Callable
from jaxtyping import Array, Float

from ..config import Config
from ..flows import denoising_ce_loss, sample_dirichlet_path
from ..models import DenoiserDiT


def make_cond_drop_mask(
    cfg: Config,
    batch_size: int,
    rng: Array | None = None,
    *,
    training: bool = True,
):
    if not cfg.conditional:
        return jnp.ones((batch_size,), dtype=bool)
    if not training or cfg.cond_drop_prob <= 0.0:
        return None
    if rng is None:
        raise ValueError("rng is required when cond_drop_prob > 0")
    return jax.random.uniform(rng, (batch_size,)) < cfg.cond_drop_prob


def build_optimizer(cfg: Config) -> optax.GradientTransformation:
    warmup_steps = max(1, int(cfg.total_steps * 0.03))
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=cfg.lr,
        warmup_steps=warmup_steps,
        decay_steps=max(warmup_steps + 1, cfg.total_steps),
        end_value=cfg.lr * 0.05,
    )
    return optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip),
        optax.adamw(schedule, weight_decay=cfg.weight_decay)
    )



def make_train_step(cfg: Config) -> Callable:

    @nnx.jit
    def train_step(
        model: DenoiserDiT,
        optimizer: nnx.Optimizer,
        x1: Float[Array, "B L"],  # noqa: F722
        cond: Float[Array, "B C"],  # noqa: F722
        rng: Array,
    ):
        # sample a per-example time and a noisy simplex point on the Dirichlet path
        B = x1.shape[0]
        k_t, k_path, k_drop = jax.random.split(rng, 3)
        t = jax.random.uniform(k_t, (B,))
        xt = sample_dirichlet_path(k_path, x1, t)

        drop_mask = make_cond_drop_mask(cfg, B, k_drop)

        def loss_fn(model: DenoiserDiT):
            logits = model(xt, t, cond, cond_drop=drop_mask)
            return denoising_ce_loss(logits, x1)

        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(model, grads)
        return loss

    return train_step

def make_eval_step(cfg: Config) -> Callable:
    @nnx.jit
    def eval_step(model: DenoiserDiT, x1, cond, rng):
        B = x1.shape[0]
        k_t, k_path = jax.random.split(rng, 2)

        t = jax.random.uniform(k_t, (B,))
        xt = sample_dirichlet_path(k_path, x1, t)

        # No random CFG dropout during validation/test; unconditional runs still
        # use the learned null condition.
        logits = model(xt, t, cond, cond_drop=make_cond_drop_mask(cfg, B, training=False))
        return denoising_ce_loss(logits, x1)

    return eval_step

@nnx.jit
def update_ema(ema_state, current_state, decay: float) :
    return jax.tree.map(lambda e, p: decay * e + (1.0 - decay) * p, ema_state, current_state)
