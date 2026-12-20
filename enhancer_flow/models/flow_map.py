
from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Float

from .denoiser import (
    ConditionEmbedder, ConvStem, DiTBlock, dirichlet_time_embedding,
)

VOCAB_SIZE = 4
EPS = 1e-6

def project_tangent(v: Float[Array, "B L K"]) -> Float[Array, "B L K"]:
    """Project a per-position vector onto the simplex tangent space (sum-zero)."""
    return v - v.mean(axis=-1, keepdims=True)


def project_to_simplex(x: Float[Array, "B L K"]) -> Float[Array, "B L K"]:
    x = jnp.clip(x, EPS, 1.0 - EPS)
    return x / x.sum(axis=-1, keepdims=True)

def path_fraction(s: Float[Array, "B"], t: Float[Array, "B"]) -> Float[Array, "B"]:
    """Fraction ``r(s,t)`` of the remaining path covered going from ``s`` to ``t``.

    Using the convex schedule on normalized time, the proportion of the
    still-to-go path consumed between ``s`` and ``t`` is ``(t - s) / (1 - s)``.
    ``r(s,s) = 0`` (identity) and ``r(s,1) = 1`` (jump to the endpoint). Clamped
    to ``[0,1]`` and guarded near ``s=1``.
    """
    denom = jnp.clip(1.0 - s, EPS, None)
    return jnp.clip((t - s) / denom, 0.0, 1.0)

class FlowMapDiT(nnx.Module):
    """Two-time map head; ``parametrization`` picks velocity vs endpoint output."""

    def __init__(self, *, seq_len: int, d_model: int = 256, n_blocks: int = 8,
                 n_heads: int = 8, cond_dim: int = 2, is_vector_cond: bool = True,
                 num_classes: int = 0, conv_layers: int = 3,
                 parametrization: str = "velocity", rngs: nnx.Rngs):
        if parametrization not in ("velocity", "endpoint"):
            raise ValueError(f"parametrization must be velocity|endpoint, got {parametrization!r}")
        self.parametrization = parametrization
        self.seq_len = seq_len
        self.d_model = d_model
        self.embed = nnx.Linear(VOCAB_SIZE, d_model, rngs=rngs)
        # No absolute positional table: position enters via RoPE inside DiTBlock attn.
        self.stem = ConvStem(d_model, n_layers=conv_layers, rngs=rngs)
        # two separate time MLPs: one for s, one for t
        self.s_mlp_in = nnx.Linear(d_model, d_model, rngs=rngs)
        self.s_mlp_out = nnx.Linear(d_model, d_model, rngs=rngs)
        self.t_mlp_in = nnx.Linear(d_model, d_model, rngs=rngs)
        self.t_mlp_out = nnx.Linear(d_model, d_model, rngs=rngs)
        self.cond_embed = ConditionEmbedder(
            cond_dim, d_model, is_vector=is_vector_cond, num_classes=num_classes, rngs=rngs
        )
        self.blocks = nnx.List([DiTBlock(d_model, n_heads, rngs=rngs) for _ in range(n_blocks)])
        self.final_norm = nnx.LayerNorm(d_model, use_scale=False, use_bias=False, rngs=rngs)
        # Head init differs by parametrization:
        #  - velocity: zero-init -> v=0 -> identity map everywhere (safe start).
        #  - endpoint: zero-init -> uniform endpoint logits -> x_hat_1 = uniform,
        #    i.e. "don't know," the correct t=0 prior belief and a stable start.
        self.head = nnx.Linear(d_model, VOCAB_SIZE, rngs=rngs,
                               kernel_init=nnx.initializers.zeros,
                               bias_init=nnx.initializers.zeros)

    def _trunk(self, xs, s, t, cond, cond_drop):
        h = self.embed(xs)
        h = self.stem(h)  # positions enter via RoPE in attn
        s_emb = self.s_mlp_out(nnx.silu(self.s_mlp_in(dirichlet_time_embedding(s, self.d_model))))
        t_emb = self.t_mlp_out(nnx.silu(self.t_mlp_in(dirichlet_time_embedding(t, self.d_model))))
        c = s_emb + t_emb + self.cond_embed(cond, cond_drop)
        for blk in self.blocks:
            h = blk(h, c)
        return self.head(self.final_norm(h))  # raw (B,L,K) head output

    def __call__(self, xs, s, t, cond, *, cond_drop=None):
        """Raw head output.

        For ``velocity`` this is the tangent velocity (sum-zero). For
        ``endpoint`` this is the endpoint LOGITS (caller softmaxes). Prefer the
        helpers ``flow_map_velocity`` / ``endpoint_distribution`` / ``apply_map``,
        which handle the parametrization correctly.
        """
        out = self._trunk(xs, s, t, cond, cond_drop)
        if self.parametrization == "velocity":
            return project_tangent(out)
        return out  # endpoint logits



# ---------------------------------------------------------------------------
# Parametrization-aware helpers. All training/sampling code uses ONLY these,
# so velocity vs endpoint is fully encapsulated here.
# ---------------------------------------------------------------------------
def endpoint_distribution(model: FlowMapDiT, xs, s, t, cond, *, cond_drop=None):
    """Predicted clean endpoint ``x_hat_1`` on the simplex (endpoint param only)."""
    logits = model._trunk(xs, s, t, cond, cond_drop)
    return jax.nn.softmax(logits, axis=-1)


def apply_map(model: FlowMapDiT, xs, s, t, cond, *, cond_drop=None):
    """X_{s,t}(x_s): jump from time ``s`` to ``t``. Identity at ``s=t``.

    - velocity param: ``project( x_s + (t-s) * v_theta )``.
    - endpoint param: ``(1-r) x_s + r * x_hat_1`` with ``r = path_fraction(s,t)``
      (a convex combination of simplex points -> stays on the simplex exactly).
    """
    if model.parametrization == "velocity":
        v = model(xs, s, t, cond, cond_drop=cond_drop)
        dt = (t - s)[:, None, None]
        return project_to_simplex(xs + dt * v)
    # endpoint parametrization
    x1 = endpoint_distribution(model, xs, s, t, cond, cond_drop=cond_drop)
    r = path_fraction(s, t)[:, None, None]
    return project_to_simplex((1.0 - r) * xs + r * x1)


def flow_map_velocity(model: FlowMapDiT, xs, s, t, cond, *, cond_drop=None):
    """Local tangent velocity of the map, used by the JVP tangent condition.

    - velocity param: the head output directly.
    - endpoint param: differentiate the endpoint map in ``t`` analytically. With
      ``X = (1-r) x_s + r x1`` and ``r = (t-s)/(1-s)``, the instantaneous velocity
      at the diagonal (``t -> s``) is ``dX/dt = (dr/dt)(x1 - x_s)`` where
      ``dr/dt = 1/(1-s)``. This is tangent (``x1`` and ``x_s`` are both on the
      simplex, so their difference is sum-zero) and gives the endpoint map a
      well-defined velocity for the Lagrangian objective.
    """
    if model.parametrization == "velocity":
        return model(xs, s, t, cond, cond_drop=cond_drop)
    x1 = endpoint_distribution(model, xs, s, t, cond, cond_drop=cond_drop)
    dr_dt = (1.0 / jnp.clip(1.0 - s, EPS, None))[:, None, None]
    return project_tangent(dr_dt * (x1 - xs))


def endpoint_from_map(model: FlowMapDiT, xt, t, cond, *, cond_drop=None):
    """The predicted clean endpoint distribution from a noised point at time t.

    Uniform interface for the consistency objectives: for the endpoint param this
    is the head's softmax directly; for the velocity param it is ``X_{t,1}(xt)``
    (jump to t=1 and read the simplex point as the endpoint distribution).
    """
    if model.parametrization == "endpoint":
        return endpoint_distribution(model, xt, t, jnp.ones_like(t), cond, cond_drop=cond_drop)
    return apply_map(model, xt, t, jnp.ones_like(t), cond, cond_drop=cond_drop)
