from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Float

from ..flows.guidance import make_cfg_velocity, make_plain_velocity
from ..flows.paths import denoising_ce_loss
from ..flows.sampler import integrate, sample_prior
from ..models import DenoiserDiT

VOCAB_SIZE = 4
EPS = 1e-6


def generate_couplings(
    model: DenoiserDiT, key: Array, cond: Float[Array, "B C"], seq_len: int,
    *, num_steps: int = 100, cfg_weight: float | None = None,
) -> tuple[Array, Array]:
    """Produce ``(x0, x1)`` couplings: prior points and their ODE endpoints.

    ``cfg_weight`` couples through the *guided* teacher if set (as in distillation).

    Returns (x0 simplex (B,L,4), x1 simplex (B,L,4)). Store many of these to disk
    to form the reflow training set.
    """
    b = cond.shape[0]
    x0 = sample_prior(key, b, seq_len)
    v_fn = make_plain_velocity(model) if cfg_weight is None else make_cfg_velocity(model, weight=cfg_weight)
    x1 = integrate(v_fn, x0, cond, num_steps=num_steps)
    return x0, x1


def linear_simplex_interp(x0: Array, x1: Array, t: Array) -> Array:
    """Straight-line interpolation on the simplex: ``(1-t) x0 + t x1``.

    Stays on the simplex because it is convex. Clipped + renormalized for the
    log-space numerics downstream.
    """
    tb = t[:, None, None]
    x = (1.0 - tb) * x0 + tb * x1
    x = jnp.clip(x, EPS, 1.0 - EPS)
    return x / x.sum(-1, keepdims=True)


@nnx.jit
def reflow_step(student: nnx.Module, optimizer: nnx.Optimizer,
                x0: Array, x1: Array, cond: Array, key: Array):
    """Retrain on coupled pairs along the straightened path.

    Target is the discrete endpoint ``argmax(x1)`` (the generated sequence); the
    student predicts it from the linearly-interpolated point. This keeps the
    stable CE objective while training on straightened couplings.
    """
    b = x0.shape[0]
    t = jax.random.uniform(key, (b,))
    xt = linear_simplex_interp(x0, x1, t)
    x1_ids = x1.argmax(-1).astype(jnp.int32)

    def loss_fn(m):
        logits = m(xt, t, cond)
        return denoising_ce_loss(logits, x1_ids)

    loss, grads = nnx.value_and_grad(loss_fn)(student)
    optimizer.update(student, grads)
    return loss
