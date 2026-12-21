from __future__ import annotations

from typing import Callable, Literal

import jax.numpy as jnp
from jaxtyping import Array, Float

from ..flows.paths import vector_field_from_logits
from ..models import DenoiserDiT

GuidanceSpace = Literal["velocity", "logits"]

def make_cfg_velocity(
    model: DenoiserDiT,
    *,
    weight: float = 1.0,
    guidance_space: GuidanceSpace = "velocity",
    legacy: bool = False,
) -> Callable[[Array, Array, Array], Array]:
    """Build a ``v_fn(xt, t, cond) -> velocity`` that applies CFG.

    The returned function is what ``flow.sampler.integrate`` consumes. ``cond`` is
    the (standardized) ``(dev, hk)`` target; the null condition is supplied by the
    model's learned null token via ``cond_drop=1``.
    """
    if guidance_space not in ("logits", "velocity"):
        raise ValueError(f"Unknown guidance space {guidance_space}")

    def velocity_fn(xt: Float[Array, "B L K"], t: Float[Array, "B"], cond: Float[Array, "B C"]) -> Float[Array, "B L K"]:
        b = xt.shape[0]
        # Batch the conditional and unconditional passes together (one forward).
        xt2 = jnp.concatenate([xt, xt], axis=0)
        t2 = jnp.concatenate([t, t], axis=0)
        cond2 = jnp.concatenate([cond, cond], axis=0)
        cond_drop = jnp.concatenate([jnp.zeros((b,)), jnp.ones((b,))], axis=0) # 0=keep, 1=drop
        logits2 = model(xt2, t2, cond2, cond_drop=cond_drop)
        logit_cond, logit_uncond = logits2[:b], logits2[b:]

        if guidance_space == "logits":
            logit_g = logit_uncond + weight * (logit_cond - logit_uncond)
            return vector_field_from_logits(logit_g, xt, t, legacy=legacy)

        v_cond = vector_field_from_logits(logit_cond, xt, t, legacy=legacy)
        v_uncond = vector_field_from_logits(logit_uncond, xt, t, legacy=legacy)
        return v_uncond + weight * (v_cond - v_uncond)


    return velocity_fn



def make_plain_velocity(model: DenoiserDiT, *, unconditional=False, legacy=False) -> Callable[[Float[Array, "B L K"], Float[Array, "B"], Float[Array, "B C"]], Float[Array, "B L K"]]:
    """Unconditional / no-CFG velocity (Phase 1, or w=1 conditional)."""
    def velocity_fn(xt, t, cond):
        if unconditional:
            logits = model(xt, t, cond, cond_drop=jnp.ones((xt.shape[0],), dtype=bool))
        else:
            logits = model(xt, t, cond)
        return vector_field_from_logits(logits, xt, t, legacy=legacy)

    return velocity_fn
