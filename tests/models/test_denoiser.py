import jax.numpy as jnp
import pytest
from flax import nnx
from enhancer_flow.data import VOCAB_SIZE
from enhancer_flow.models.denoiser import (
    dirichlet_time_embedding,
    rope_tables,
    RoPESelfAttention,
    ConditionEmbedder,
    DiTBlock,
    DenoiserDiT,
)


def test_output_shape():
    t = jnp.linspace(0.0, 1.0, 8)
    emb = dirichlet_time_embedding(t, dim=16)
    assert emb.shape == (8, 16)


def test_zero_time_is_all_ones_then_zeros():
    """At t=0 every arg is 0, so sin(0)=0 and cos(0)=1 for every frequency."""
    t = jnp.zeros((4,))
    emb = dirichlet_time_embedding(t, dim=16)
    half = 16 // 2

    assert jnp.allclose(emb[:, :half], 0.0, atol=1e-6)
    assert jnp.allclose(emb[:, half:], 1.0, atol=1e-6)


def test_rope_self_attention_output_shape():
    attn = RoPESelfAttention(d_model=16, n_heads=4, attn_impl=None, rngs=nnx.Rngs(0))
    x = jnp.ones((2, 6, 16))
    out = attn(x)
    assert out.shape == x.shape


def test_dit_block_output_shape():
    block = DiTBlock(d_model=16, n_heads=4, rngs=nnx.Rngs(0))
    x = jnp.ones((2, 6, 16))
    cond = jnp.ones((2, 16))
    out = block(x, cond)
    assert out.shape == x.shape


def test_denoiser_dit_output_shape():
    model = DenoiserDiT(seq_len=6, d_model=16, n_heads=4, n_layers=2, cond_dim=2, rngs=nnx.Rngs(0))
    xt = jnp.zeros((2, 6, VOCAB_SIZE))
    t = jnp.full((2,), 0.5)
    cond = jnp.ones((2, 2))
    logits = model(xt, t, cond)
    assert logits.shape == (2, 6, VOCAB_SIZE)


def test_denoiser_dit_zero_init_head_gives_uniform_logits():
    """Head is zero-init, so a freshly constructed model should output all-zero logits."""
    model = DenoiserDiT(seq_len=6, d_model=16, n_heads=4, n_layers=2, cond_dim=2, rngs=nnx.Rngs(0))
    xt = jnp.zeros((2, 6, VOCAB_SIZE))
    t = jnp.full((2,), 0.5)
    cond = jnp.ones((2, 2))
    logits = model(xt, t, cond)
    assert jnp.allclose(logits, 0.0)


def test_rope_self_attention_rejects_indivisible_heads():
    with pytest.raises(ValueError):
        RoPESelfAttention(d_model=17, n_heads=4, attn_impl=None, rngs=nnx.Rngs(0))


def test_rope_tables_identity_at_position_zero():
    """Position 0 has zero rotation angle: cos=1, sin=0."""
    cos, sin = rope_tables(seq_len=5, head_dim=8)
    assert jnp.allclose(cos[0], 1.0)
    assert jnp.allclose(sin[0], 0.0)


def test_dit_block_is_identity_at_init():
    """AdaLN-Zero gates are zero-init, so the block should start as a no-op."""
    block = DiTBlock(d_model=16, n_heads=4, rngs=nnx.Rngs(0))
    x = jnp.array(nnx.Rngs(1).params.normal((2, 6, 16)))
    cond = jnp.ones((2, 16))
    out = block(x, cond)
    assert jnp.allclose(out, x, atol=1e-5)


def test_condition_embedder_drop_mask_uses_null_regardless_of_cond():
    embedder = ConditionEmbedder(cond_dim=2, d_model=8, rngs=nnx.Rngs(0))
    drop_mask = jnp.ones((2,))
    cond_a = jnp.zeros((2, 2))
    cond_b = jnp.array([[3.0, -1.0], [5.0, 2.0]])
    out_a = embedder(cond_a, drop_mask=drop_mask)
    out_b = embedder(cond_b, drop_mask=drop_mask)
    assert jnp.allclose(out_a, out_b)
