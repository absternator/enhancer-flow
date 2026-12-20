from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Float

from enhancer_flow.models.denoiser import DenoiserDiT

from ..flows.guidance import make_cfg_velocity, make_plain_velocity
from ..flows.paths import denoising_ce_loss
from ..flows.sampler import generate, sample_prior


def make_teacher_endpoints(
    teacher: DenoiserDiT, key: Array, cond: Float[Array, "B C"], seq_len: int,
    *, num_steps: int = 100, cfg_weight: float | None = None,
) -> tuple[Array, Array]:
    """Generate (x0 prior, x1 teacher-endpoint ids) couplings.

    Returns (x0 simplex prior, x1_ids) — x0 is the student's input, x1_ids is the
    distillation target. ``cfg_weight`` distills the *guided* generator if set.
    """
    b = cond.shape[0]
    x0 = sample_prior(key, b, seq_len)
    if cfg_weight is None:
        v_fn = make_plain_velocity(teacher)
    else:
        v_fn = make_cfg_velocity(teacher, weight=cfg_weight)
    from ..flows.sampler import integrate
    x1 = integrate(v_fn, x0, cond, num_steps=num_steps)
    return x0, x1.argmax(-1).astype(jnp.int32)

@nnx.jit
def distill_step(student: nnx.Module, optimizer: nnx.Optimizer,
                 x0: Array, x1_ids: Array, cond: Array):
    """One distillation update: student maps prior x0 -> teacher endpoint x1."""
    b = x0.shape[0]
    t0 = jnp.zeros((b,))  # student is queried at t=0 (one shot from the prior)

    def loss_fn(m):
        logits = m(x0, t0, cond)
        return denoising_ce_loss(logits, x1_ids)

    loss, grads = nnx.value_and_grad(loss_fn)(student)
    optimizer.update(student, grads)
    return loss

def one_step_generate(student: DenoiserDiT, key: Array, cond: Array, seq_len: int) -> Array:
    """1-NFE generation: a single student forward from the prior, then argmax."""
    b = cond.shape[0]
    x0 = sample_prior(key, b, seq_len)
    t0 = jnp.zeros((b,))
    logits = student(x0, t0, cond)
    return logits.argmax(-1).astype(jnp.int32)