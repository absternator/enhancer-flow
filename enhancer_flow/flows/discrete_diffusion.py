"""Absorbing-state (masked) discrete diffusion baseline — D3PM-style (Phase 3).

This is the diffusion foil from plan section 7. Forward process progressively
replaces tokens with an absorbing [MASK] state; the network predicts the clean
tokens at masked positions (the MaskGIT / MD4 objective). Sampling iteratively
unmasks.

The write-up's clean unifying point: **masked discrete diffusion is a special
case of discrete flow matching** — same denoiser target (predict clean tokens),
different corruption process and sampler. We reuse the SAME DiT denoiser as the
flow model (with the uniform point encoding [MASK]) so the comparison isolates the
generative *process*, not the architecture.

NFE here = number of unmasking iterations, directly comparable to flow NFE.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

VOCAB_SIZE = 4
MASK_ID = VOCAB_SIZE  # the absorbing state id (=4)


def mask_schedule(t: Array) -> Array:
    """Fraction of positions masked at time t in [0,1]. Cosine schedule.

    t=0 -> nothing masked (clean); t=1 -> everything masked. We TRAIN by sampling
    t and masking that fraction; we SAMPLE by stepping t from 1 -> 0.
    """
    return jnp.cos((1.0 - t) * jnp.pi / 2.0)  # 1 at t=1, 0 at t=0


def corrupt(key: Array, tokens: Int[Array, "B L"], t: Array) -> tuple[Array, Array]:
    """Mask each position independently with prob ``mask_schedule(t)``.

    Returns (corrupted_tokens, mask) where mask=1 at positions that were masked
    (i.e. the positions the loss is computed on).
    """
    b, length = tokens.shape
    p = mask_schedule(t)[:, None]  # (B,1)
    u = jax.random.uniform(key, (b, length))
    is_masked = u < p
    corrupted = jnp.where(is_masked, MASK_ID, tokens)
    return corrupted, is_masked.astype(jnp.float32)


def to_input_onehot(tokens: Int[Array, "B L"]) -> Float[Array, "B L K"]:
    """One-hot over the 4 bases; the [MASK] id maps to the uniform simplex point
    so the existing 4-channel DiT denoiser can consume masked diffusion inputs
    unchanged (mask reads as 'maximally uncertain', same as the flow prior)."""
    onehot = jax.nn.one_hot(jnp.clip(tokens, 0, VOCAB_SIZE - 1), VOCAB_SIZE)
    is_mask = (tokens == MASK_ID)[..., None]
    uniform = jnp.full_like(onehot, 1.0 / VOCAB_SIZE)
    return jnp.where(is_mask, uniform, onehot)


def diffusion_loss(logits: Array, tokens: Int[Array, "B L"], mask: Array) -> Array:
    """Cross-entropy on masked positions only (predict the clean token)."""
    logp = jax.nn.log_softmax(logits, axis=-1)
    onehot = jax.nn.one_hot(tokens, VOCAB_SIZE)
    ce = -(onehot * logp).sum(-1) * mask
    return ce.sum() / jnp.maximum(mask.sum(), 1.0)


def diffusion_sample(model, key: Array, cond: Float[Array, "B C"], seq_len: int,
                     *, num_steps: int = 20, temperature: float = 1.0) -> Array:
    """Iterative unmasking from fully-masked to clean. NFE = num_steps."""
    if num_steps < 1 or temperature <= 0:
        raise ValueError("Use positive steps and temperature")
    b = cond.shape[0]
    tokens = jnp.full((b, seq_len), MASK_ID, dtype=jnp.int32)
    times = jnp.linspace(1.0, 0.0, num_steps + 1)

    def step(carry, idx):
        toks, k = carry
        t_cur, t_next = times[idx], times[idx + 1]
        x_in = to_input_onehot(toks)
        tvec = jnp.full((b,), t_cur)
        logits = model(x_in, tvec, cond)              # (B,L,4)
        k, sk = jax.random.split(k)
        pred = jax.random.categorical(sk, logits / temperature)  # (B,L)
        # how many should remain masked after this step
        keep_masked_frac = mask_schedule(t_next)
        # confidence = max prob; unmask the most confident positions first
        conf = jax.nn.softmax(logits, -1).max(-1)
        conf = jnp.where(toks == MASK_ID, conf, -jnp.inf)  # only consider masked
        n_keep = jnp.round(keep_masked_frac * seq_len).astype(jnp.int32)
        # keep the n_keep least-confident masked positions masked. Rank all
        # positions by confidence (already-unmasked ones are -inf, so they occupy
        # ranks 0..U-1); a masked position's rank *among masked* is rank - U.
        # Rank-based selection keeps exactly n_keep masked, even with ties.
        is_masked = toks == MASK_ID
        n_unmasked = (~is_masked).sum(-1, keepdims=True)           # (B,1)
        rank = jnp.argsort(jnp.argsort(conf, axis=-1), axis=-1)    # (B,L)
        still_masked = is_masked & ((rank - n_unmasked) < n_keep)
        new = jnp.where(is_masked & (~still_masked), pred, toks)
        return (new, k), None

    (tokens, _), _ = jax.lax.scan(step, (tokens, key), jnp.arange(num_steps))
    return tokens
