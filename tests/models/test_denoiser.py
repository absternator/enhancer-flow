import jax.numpy as jnp
from enhancer_flow.models.denoiser import fourier_time_embedding


def test_output_shape():
    t = jnp.linspace(0.0, 1.0, 8)
    emb = fourier_time_embedding(t, dim=16)
    assert emb.shape == (8, 16)


def test_zero_time_is_all_ones_then_zeros():
    """At t=0 every arg is 0, so sin(0)=0 and cos(0)=1 for every frequency."""
    t = jnp.zeros((4,))
    emb = fourier_time_embedding(t, dim=16)
    half = 16 // 2

    assert jnp.allclose(emb[:, :half], 0.0, atol=1e-6)
    assert jnp.allclose(emb[:, half:], 1.0, atol=1e-6)
