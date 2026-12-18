
from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Float, Int


from ..data.encoding import VOCAB_SIZE


class CausalBlock(nnx.Module):
    def __init__(self, d_model: int, n_heads: int, *, rngs: nnx.Rngs):
        self.norm1 = nnx.LayerNorm(d_model, rngs=rngs)
        self.attn = nnx.MultiHeadAttention(
            num_heads=n_heads, in_features=d_model, decode=False, rngs=rngs
        )
        self.norm2 = nnx.LayerNorm(d_model, rngs=rngs)
        self.mlp_in = nnx.Linear(d_model, 4 * d_model, rngs=rngs)
        self.mlp_out = nnx.Linear(4 * d_model, d_model, rngs=rngs)

    def __call__(self, x: Array, mask: Array) -> Array:
        h = self.norm1(x)
        x = x + self.attn(h, mask=mask)
        h = self.norm2(x)
        x = x + self.mlp_out(nnx.gelu(self.mlp_in(h)))
        return x

class ARTransformer(nnx.Module):
    """Decoder-only LM: predicts the next nucleotide given the prefix + condition."""

    def __init__(self, *, seq_len: int, d_model: int = 256, n_blocks: int = 8,
                 n_heads: int = 8, cond_dim: int = 2, rngs: nnx.Rngs):
        self.seq_len = seq_len
        self.d_model = d_model
        # +1 vocab slot for a BOS token at position 0
        self.tok_embed = nnx.Embed(VOCAB_SIZE + 1, d_model, rngs=rngs)
        self.pos = nnx.Param(jax.random.normal(rngs.params(), (1, seq_len + 1, d_model)) * 0.02)
        self.cond_proj = nnx.Linear(cond_dim, d_model, rngs=rngs)
        self.blocks = nnx.List([CausalBlock(d_model, n_heads, rngs=rngs) for _ in range(n_blocks)])
        self.norm_f = nnx.LayerNorm(d_model, rngs=rngs)
        self.head = nnx.Linear(d_model, VOCAB_SIZE, rngs=rngs)

    def __call__(self, tokens: Int[Array, "B L"], cond: Float[Array, "B C"]) -> Array:
        """tokens: ids 0..3 (length L). Returns next-token logits (B, L, 4)."""
        b, length = tokens.shape
        bos = jnp.full((b, 1), VOCAB_SIZE, dtype=tokens.dtype)  # BOS id = 4
        inp = jnp.concatenate([bos, tokens], axis=1)            # (B, L+1)
        h = self.tok_embed(inp) + self.pos[..., : length + 1, :]
        # inject condition additively into the prefix (broadcast over positions)
        h = h + self.cond_proj(cond)[:, None, :]
        causal = nnx.make_causal_mask(jnp.ones((b, length + 1)))
        for blk in self.blocks:
            h = blk(h, causal)
        h = self.norm_f(h)
        logits = self.head(h)            # (B, L+1, 4)
        return logits[:, :length]        # predict positions 0..L-1 from prefixes


def ar_loss(logits: Array, tokens: Int[Array, "B L"]) -> Array:
    logp = jax.nn.log_softmax(logits, axis=-1)
    onehot = jax.nn.one_hot(tokens, VOCAB_SIZE)
    return -(onehot * logp).sum(-1).mean()


def ar_sample(model: ARTransformer, key: Array, cond: Float[Array, "B C"],
              seq_len: int, *, temperature: float = 1.0) -> Array:
    """Sequential sampling. Cost = seq_len forward passes (the AR NFE)."""
    b = cond.shape[0]
    tokens = jnp.zeros((b, seq_len), dtype=jnp.int32)

    def step(carry, i):
        toks, k = carry
        logits = model(toks, cond)            # (B, L, 4)
        k, sk = jax.random.split(k)
        nxt = jax.random.categorical(sk, logits[:, i] / temperature)  # (B,)
        toks = toks.at[:, i].set(nxt.astype(jnp.int32))
        return (toks, k), None

    (tokens, _), _ = jax.lax.scan(step, (tokens, key), jnp.arange(seq_len))
    return tokens