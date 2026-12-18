from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Float, Int

VOCAB_SIZE = 4
MASK_ID = VOCAB_SIZE


def corrupt_masked(key: Array, tokens: Int[Array, "B L"], t: Array):
    """Linear masking interpolation: P(unmasked at time t) = t.

    At t=0 fully masked (source), t=1 clean (data) — the standard DFM masked
    interpolant. Returns (xt_tokens, was_masked_mask)."""
    b, length = tokens.shape
    keep = jax.random.uniform(key, (b, length)) < t[:, None]  # unmasked w.p. t
    xt = jnp.where(keep, tokens, MASK_ID)
    return xt, (~keep).astype(jnp.float32)


def to_input_onehot(tokens: Int[Array, "B L"]) -> Float[Array, "B L K"]:
    onehot = jax.nn.one_hot(jnp.clip(tokens, 0, VOCAB_SIZE - 1), VOCAB_SIZE)
    is_mask = (tokens == MASK_ID)[..., None]
    return jnp.where(is_mask, jnp.full_like(onehot, 1.0 / VOCAB_SIZE), onehot)


def dfm_loss(logits: Array, tokens: Int[Array, "B L"], masked: Array) -> Array:
    """CE on currently-masked positions (predict the clean token)."""
    logp = jax.nn.log_softmax(logits, -1)
    onehot = jax.nn.one_hot(tokens, VOCAB_SIZE)
    ce = -(onehot * logp).sum(-1) * masked
    return ce.sum() / jnp.maximum(masked.sum(), 1.0)


def dfm_sample(model, key: Array, cond: Float[Array, "B C"], seq_len: int,
               *, num_steps: int = 50) -> Array:
    """Integrate the masked-source CTMC from t=0 (all mask) to t=1 (clean).

    Per-position unmasking rate for the masked interpolant is ``1/(1-t)`` toward
    the predicted clean token; we Euler-step the implied unmask probability
    ``dt/(1-t)`` and resample masked positions from the predicted distribution.
    NFE = num_steps.
    """
    b = cond.shape[0]
    tokens = jnp.full((b, seq_len), MASK_ID, dtype=jnp.int32)
    dt = 1.0 / num_steps

    def step(carry, i):
        toks, k = carry
        t = i * dt
        x_in = to_input_onehot(toks)
        tvec = jnp.full((b,), t)
        logits = model(x_in, tvec, cond)
        probs = jax.nn.softmax(logits, -1)
        # unmask probability for this step (clipped to avoid 1/(1-t) blow-up)
        p_unmask = jnp.clip(dt / jnp.maximum(1.0 - t, 1e-3), 0.0, 1.0)
        k, k1, k2 = jax.random.split(k, 3)
        do_unmask = (jax.random.uniform(k1, (b, seq_len)) < p_unmask) & (toks == MASK_ID)
        sampled = jax.random.categorical(k2, logits)  # (B,L) draw from predicted clean
        new = jnp.where(do_unmask, sampled.astype(jnp.int32), toks)
        return (new, k), None

    (tokens, _), _ = jax.lax.scan(step, (tokens, key), jnp.arange(num_steps))
    # force-decode any positions still masked at t=1 via the final argmax
    x_in = to_input_onehot(tokens)
    logits = model(x_in, jnp.full((b,), 1.0), cond)
    final = jnp.where(tokens == MASK_ID, logits.argmax(-1).astype(jnp.int32), tokens)
    return final
