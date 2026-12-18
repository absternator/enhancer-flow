from enhancer_flow.models import DenoiserDiT
from flax import nnx
import jax.numpy as jnp
from enhancer_flow.flows.guidance import make_cfg_velocity
from enhancer_flow.flows.sampler import generate
from enhancer_flow.flows import discrete_diffusion as dd
from enhancer_flow.flows import discrete_fm as dfm
from enhancer_flow.models import ARTransformer, ar_loss, ar_sample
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


# ---------------- Phase 3: baselines ----------------
def test_ar_baseline_train_and_sample():
    model = ARTransformer(seq_len=L, d_model=32, n_blocks=2, n_heads=4, rngs=nnx.Rngs(0))
    tokens = jax.random.randint(jax.random.key(1), (B, L), 0, K)
    logits = model(tokens, _cond())
    assert logits.shape == (B, L, K)
    assert jnp.isfinite(ar_loss(logits, tokens))
    sampled = ar_sample(model, jax.random.key(2), _cond(), L)
    assert sampled.shape == (B, L)


def test_masked_diffusion_train_and_sample():
    model = _denoiser()
    tokens = jax.random.randint(jax.random.key(1), (B, L), 0, K)
    t = jax.random.uniform(jax.random.key(2), (B,))
    corrupted, mask = dd.corrupt(jax.random.key(3), tokens, t)
    x_in = dd.to_input_onehot(corrupted)
    logits = model(x_in, t, _cond())
    assert jnp.isfinite(dd.diffusion_loss(logits, tokens, mask))
    out = dd.diffusion_sample(model, jax.random.key(4), _cond(), L, num_steps=5)
    assert out.shape == (B, L) and jnp.all(out < K)  # no MASK left


def test_discrete_fm_train_and_sample():
    model = _denoiser()
    tokens = jax.random.randint(jax.random.key(1), (B, L), 0, K)
    t = jax.random.uniform(jax.random.key(2), (B,))
    xt, masked = dfm.corrupt_masked(jax.random.key(3), tokens, t)
    logits = model(dfm.to_input_onehot(xt), t, _cond())
    assert jnp.isfinite(dfm.dfm_loss(logits, tokens, masked))
    out = dfm.dfm_sample(model, jax.random.key(4), _cond(), L, num_steps=8)
    assert out.shape == (B, L) and jnp.all(out < K)

