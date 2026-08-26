from enhancer_flow.models import DenoiserDiT
from flax import nnx
import jax.numpy as jnp
from enhancer_flow.flows.guidance import make_cfg_velocity
from enhancer_flow.flows.sampler import generate
import jax

L, B, K = 32, 8, 4


def _denoiser():
    return DenoiserDiT(seq_len=L, d_model=32, n_blocks=2, n_heads=4, rngs=nnx.Rngs(0))

def _cond():
    return jnp.zeros((B, 2), dtype=jnp.float32)


# ---------------- Phase 2 ----------------
def test_cfg_sampling_shapes():
    model = _denoiser()
    v_fn = make_cfg_velocity(model, weight=2.0)
    out = generate(v_fn, jax.random.key(0), _cond(), L, num_steps=4)

    assert out.shape == (B, L, K)
    assert jnp.allclose(out.sum(axis=-1), 1.0, atol=1e-5)

def test_cfg_sampling_shapes_with_logits():
    model = _denoiser()
    v_fn = make_cfg_velocity(model, weight=2.0, guidance_space="logits")
    out = generate(v_fn, jax.random.key(0), _cond(), L, num_steps=4)

    assert out.shape == (B, L, K)
    assert jnp.allclose(out.sum(axis=-1), 1.0, atol=1e-5)