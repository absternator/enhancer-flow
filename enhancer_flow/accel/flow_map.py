"""Flow-map self-distillation losses + sampler (Phase 4, Advanced frontier).

Collapses generation to 1-2 NFE. Works with BOTH flow-map parametrizations
(``velocity`` and ``endpoint`` -- see ``models/flow_map.py``); every objective
here uses only the parametrization-aware helpers, so the same training code drives
either map.

OBJECTIVES
==========

Teacher-based distillation (needs a trained Phase-1/2 denoiser):
  - ``lmm_distill_step``         -- Lagrangian flow-map matching: enforce the
                                     tangent condition d/dt X_{s,t} = b_t(X_{s,t})
                                     with the teacher velocity as b; d/dt via JVP.
  - ``consistency_distill_step`` -- MSE endpoint consistency with an EMA target.
  - ``endpoint_consistency_step``-- anchored cross-entropy endpoint consistency.

Teacher-free self-distillation (no denoiser; the map teaches itself):
  - ``bootstrap_distill_step``   -- semigroup/self-consistency: a single big jump
                                     X_{s,t} must equal two smaller chained jumps
                                     X_{u,t} . X_{s,u} (u in [s,t]) under an EMA
                                     target. This is the property that *defines* a
                                     flow map; training it directly removes the
                                     teacher. An anchor at the diagonal keeps the
                                     instantaneous velocity tied to the Dirichlet
                                     field so the map learns the right dynamics.

GUIDANCE
========
``flow_map_generate`` optionally applies classifier-free guidance in endpoint /
velocity space, so the controllability distilled from a guided teacher is usable
at 1-2 NFE sampling time.

The JVP nesting (reverse-mode grad over params, forward-mode jvp over time) is the
composed-AD JAX makes clean; verified numerically in the Phase-4 tests.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jaxtyping import Array, Float

from ..flows.paths import sample_dirichlet_path, vector_field_from_logits
from ..flows.sampler import sample_prior
from ..models.flow_map import (
    FlowMapDiT, apply_map, endpoint_from_map, flow_map_velocity, path_fraction,
    project_to_simplex,
)

VOCAB_SIZE = 4


# ---------------------------------------------------------------------------
# Teacher velocity (optionally classifier-free guided), used as the distillation
# target b_t(x). Guiding the teacher is what makes the 1-step student controllable.
# ---------------------------------------------------------------------------
def teacher_velocity(teacher: nnx.Module, x, t, cond, *,
                     cfg_weight: float | None = None):
    """Frozen-teacher velocity field b_t(x) from the Phase-1/2 denoiser.

    If ``cfg_weight`` is given, blends conditional/unconditional teacher velocities
    (``v = v_uncond + w (v_cond - v_uncond)``) so the distilled map inherits the
    guided behaviour. The null condition uses the teacher's learned null token
    (``cond_drop=1``).
    """
    if cfg_weight is None:
        logits = teacher(x, t, cond)
        return vector_field_from_logits(logits, x, t)
    b = x.shape[0]
    x2 = jnp.concatenate([x, x], 0)
    t2 = jnp.concatenate([t, t], 0)
    c2 = jnp.concatenate([cond, cond], 0)
    drop = jnp.concatenate([jnp.zeros((b,)), jnp.ones((b,))], 0)
    lg = teacher(x2, t2, c2, cond_drop=drop)
    v_cond = vector_field_from_logits(lg[:b], x, t)
    v_unc = vector_field_from_logits(lg[b:], x, t)
    return v_unc + cfg_weight * (v_cond - v_unc)


# ---------------------------------------------------------------------------
# 1. Lagrangian flow-map matching (general map; teacher velocity as target).
# ---------------------------------------------------------------------------
@nnx.jit
def lmm_distill_step(student: FlowMapDiT, optimizer: nnx.Optimizer,
                     teacher: nnx.Module, x1_ids: Array, cond: Array, key: Array,
                     *, cfg_weight: float | None = None):
    """One Lagrangian flow-map matching update (distillation from a teacher).

    Samples (s, t) with s <= t and a point x_s on the Dirichlet path at s, then
    enforces d/dt X_{s,t}(x_s) = b_t(X_{s,t}(x_s)) via a JVP in the time input.
    Works for either parametrization (``flow_map_velocity`` / ``apply_map`` adapt).
    """
    b = x1_ids.shape[0]
    k_t, k_s, k_path = jax.random.split(key, 3)
    a = jax.random.uniform(k_t, (b,))
    bb = jax.random.uniform(k_s, (b,))
    s = jnp.minimum(a, bb)
    t = jnp.maximum(a, bb)
    xs = sample_dirichlet_path(k_path, x1_ids, s)

    def loss_fn(m):
        # Differentiate the actual jump including clipping and normalization.
        # v + dt * dv/dt only differentiates the unprojected residual.
        def jump(t_):
            return apply_map(m, xs, s, t_, cond)
        X, dX_dt = jax.jvp(jump, (t,), (jnp.ones_like(t),))
        target = teacher_velocity(teacher, jax.lax.stop_gradient(X), t, cond, cfg_weight=cfg_weight)
        target = jax.lax.stop_gradient(target)
        return jnp.mean((dX_dt - target) ** 2)

    loss, grads = nnx.value_and_grad(loss_fn)(student)
    optimizer.update(student, grads)
    return loss


# ---------------------------------------------------------------------------
# 2/3. Endpoint consistency (MSE and cross-entropy / ECLD variants).
# ---------------------------------------------------------------------------
@nnx.jit
def consistency_distill_step(student: FlowMapDiT, target_model: FlowMapDiT,
                             optimizer: nnx.Optimizer, teacher: nnx.Module,
                             x1_ids: Array, cond: Array, key: Array,
                             *,  cfg_weight: float | None = None):
    """One MSE endpoint-consistency update with an EMA target network.

    x_t on the path at t; one guided teacher Euler step to x_{t+d}; the student's
    endpoint at (x_t,t) must match the EMA target's endpoint at (x_{t+d},t+d).
    """
    b = x1_ids.shape[0]
    k_t, k_path = jax.random.split(key, 2)
    delta = 1.0 / 64.0
    t = jax.random.uniform(k_t, (b,), minval=0.0, maxval=1.0 - delta)
    xt = sample_dirichlet_path(k_path, x1_ids, t)
    v = teacher_velocity(teacher, xt, t, cond, cfg_weight=cfg_weight)
    xt_next = project_to_simplex(xt + delta * v)
    t_next = t + delta

    def loss_fn(m):
        pred = endpoint_from_map(m, xt, t, cond)
        tgt = jax.lax.stop_gradient(endpoint_from_map(target_model, xt_next, t_next, cond))
        # A constant predictor satisfies unanchored consistency exactly.
        # Match the CE variant's relative supervised weight.
        clean = jax.nn.one_hot(x1_ids, VOCAB_SIZE)
        return jnp.mean((pred - tgt) ** 2) + 0.1 * jnp.mean((pred - clean) ** 2)

    loss, grads = nnx.value_and_grad(loss_fn)(student)
    optimizer.update(student, grads)
    return loss


@nnx.jit
def endpoint_consistency_step(student: FlowMapDiT, target_model: FlowMapDiT,
                              optimizer: nnx.Optimizer, teacher: nnx.Module,
                              x1_ids: Array, cond: Array, key: Array,
                              *,  cfg_weight: float | None = None):
    """Anchored cross-entropy endpoint consistency.

    Same setup as ``consistency_distill_step`` but the consistency term is a
    cross-entropy between the student endpoint distribution and the EMA target,
    plus a light anchor to the true endpoint. Only terminal jumps are trained.
    This differs from ECLD, which also includes temporal drift.
    """
    b = x1_ids.shape[0]
    k_t, k_path = jax.random.split(key, 2)
    delta = 1.0 / 64.0
    t = jax.random.uniform(k_t, (b,), minval=0.0, maxval=1.0 - delta)
    xt = sample_dirichlet_path(k_path, x1_ids, t)
    v = teacher_velocity(teacher, xt, t, cond, cfg_weight=cfg_weight)
    xt_next = project_to_simplex(xt + delta * v)
    t_next = t + delta
    onehot = jax.nn.one_hot(x1_ids, VOCAB_SIZE)

    def loss_fn(m):
        p_student = endpoint_from_map(m, xt, t, cond)
        p_target = jax.lax.stop_gradient(endpoint_from_map(target_model, xt_next, t_next, cond))
        logp = jnp.log(jnp.clip(p_student, 1e-7, 1.0))
        consistency = -(p_target * logp).sum(-1).mean()
        anchor = -(onehot * logp).sum(-1).mean()
        return consistency + 0.1 * anchor

    loss, grads = nnx.value_and_grad(loss_fn)(student)
    optimizer.update(student, grads)
    return loss


# ---------------------------------------------------------------------------
# 4. Teacher-free bootstrapping (semigroup self-consistency).
# ---------------------------------------------------------------------------
@nnx.jit
def bootstrap_distill_step(student: FlowMapDiT, target_model: FlowMapDiT,
                           optimizer: nnx.Optimizer, x1_ids: Array, cond: Array,
                           key: Array, *,
                           anchor_weight: float = 0.25, s_min: float = 0.0):
    """One teacher-free self-distillation update (no denoiser needed).

    Enforces the SEMIGROUP property that defines a flow map: one big jump equals
    two chained small jumps. With s <= u <= t and x_s on the path at s,

        X_{s,t}(x_s)  ==  X_{u,t}( X_{s,u}(x_s) ),

    where the right-hand side uses the EMA target ``theta^-`` (stop-grad) for
    stability (a la consistency models). This alone is under-determined (the
    identity satisfies it), so we add a DIAGONAL ANCHOR tying the instantaneous
    velocity to the analytic Dirichlet field built from the *clean* label: at the
    sampled x_s, ``flow_map_velocity(s,s)`` should match
    ``vector_field_from_logits`` evaluated with the true one-hot posterior. That
    anchor injects the correct local dynamics; the semigroup term then propagates
    it to large jumps. Result: a flow map trained with no separate teacher model.
    """
    b = x1_ids.shape[0]
    k1, _, _, k_path = jax.random.split(key, 4)
    # Include the high-noise interval used at inference.
    r = jnp.sort(jax.random.uniform(k1, (b, 3), minval=s_min, maxval=1.0), axis=1)
    s, u, t = r[:, 0], r[:, 1], r[:, 2]
    xs = sample_dirichlet_path(k_path, x1_ids, s)

    # diagonal anchor target: the true-posterior Dirichlet velocity at (xs, s).
    # Clip its magnitude so the (sharp, near-vertex) anchor cannot dominate the
    # semigroup term and destabilise training.
    true_logits = 30.0 * jax.nn.one_hot(x1_ids, VOCAB_SIZE)
    v_anchor = vector_field_from_logits(true_logits, xs, s)
    # Uniform rescaling bounds the largest coordinate while preserving tangency.
    v_anchor /= jnp.maximum(1.0, jnp.max(jnp.abs(v_anchor), axis=-1, keepdims=True) / 2.0)
    v_anchor = jax.lax.stop_gradient(v_anchor)

    def loss_fn(m):
        # one big jump (gradient flows here)
        X_big = apply_map(m, xs, s, t, cond)
        # two chained jumps via EMA target (stop-grad)
        x_mid = apply_map(target_model, xs, s, u, cond)
        X_two = apply_map(target_model, jax.lax.stop_gradient(x_mid), u, t, cond)
        X_two = jax.lax.stop_gradient(X_two)
        semigroup = jnp.mean((X_big - X_two) ** 2)
        # diagonal velocity anchor
        v_diag = flow_map_velocity(m, xs, s, s, cond)
        anchor = jnp.mean((v_diag - v_anchor) ** 2)
        return semigroup + anchor_weight * anchor

    loss, grads = nnx.value_and_grad(loss_fn)(student)
    optimizer.update(student, grads)
    return loss


def ema_update(target_state, online_state, decay: float = 0.999):
    """EMA of params for the consistency / bootstrap target network theta^-."""
    return jax.tree.map(lambda e, p: decay * e + (1 - decay) * p, target_state, online_state)


# ---------------------------------------------------------------------------
# Sampling: 1-step and few-step generation, optionally classifier-free guided.
# ---------------------------------------------------------------------------
def _guided_jump(model: FlowMapDiT, x, s, t, cond, cfg_weight):
    """One flow-map jump with optional CFG.

    Guidance is applied in the map's natural output space: for the endpoint
    parametrization we blend endpoint distributions; for velocity we blend
    velocities. ``cfg_weight=None`` is the plain (conditional) jump.
    """
    if cfg_weight is None:
        return apply_map(model, x, s, t, cond)
    b = x.shape[0]
    if model.parametrization == "endpoint":
        from ..models.flow_map import endpoint_distribution
        p_cond = endpoint_distribution(model, x, s, t, cond, cond_drop=jnp.zeros((b,)))
        p_unc = endpoint_distribution(model, x, s, t, cond, cond_drop=jnp.ones((b,)))
        p = project_to_simplex(p_unc + cfg_weight * (p_cond - p_unc))
        rr = path_fraction(s, t)[:, None, None]
        return project_to_simplex((1.0 - rr) * x + rr * p)
    # velocity parametrization
    v_cond = flow_map_velocity(model, x, s, t, cond, cond_drop=jnp.zeros((b,)))
    v_unc = flow_map_velocity(model, x, s, t, cond, cond_drop=jnp.ones((b,)))
    v = v_unc + cfg_weight * (v_cond - v_unc)
    dt = (t - s)[:, None, None]
    return project_to_simplex(x + dt * v)


def flow_map_generate(model: FlowMapDiT, key: Array, cond: Float[Array, "B C"],
                      seq_len: int, *, num_steps: int = 1,
                      cfg_weight: float | None = None,
                      return_simplex: bool = False) -> Array:
    """Few-step generation by chaining flow-map jumps over a uniform time grid.

    ``num_steps=1`` is a single jump X_{0,1} (1 NFE -- the headline; 2 NFE if
    guided). ``num_steps=2`` chains X_{0,0.5} then X_{0.5,1}, and so on. With
    ``cfg_weight`` set, each jump applies classifier-free guidance. Returns clean
    ids, or the final simplex state if ``return_simplex``.
    """
    if num_steps < 1:
        raise ValueError("Use at least one jump")
    b = cond.shape[0]
    x = sample_prior(key, b, seq_len)
    times = np.linspace(0.0, 1.0, num_steps + 1)  # numpy: concrete, so this also works under jit
    # python loop over the (small) step count so cfg branching stays simple
    for i in range(num_steps):
        s = jnp.full((b,), float(times[i]))
        t = jnp.full((b,), float(times[i + 1]))
        x = _guided_jump(model, x, s, t, cond, cfg_weight)
    if return_simplex:
        return x
    return x.argmax(-1).astype(jnp.int32)
