from enhancer_flow.models import DenoiserDiT
from flax import nnx
import jax.numpy as jnp
from enhancer_flow.flows.guidance import make_cfg_velocity
from enhancer_flow.flows.sampler import generate
from enhancer_flow.flows import discrete_diffusion as dd
from enhancer_flow.flows import discrete_fm as dfm
from enhancer_flow.models import ARTransformer, ar_loss, ar_sample
from enhancer_flow.accel.distillation import make_teacher_endpoints, distill_step, one_step_generate
from enhancer_flow.accel.reflow import generate_couplings, reflow_step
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

# ---------------- Phase 3: acceleration ----------------
def test_distillation_roundtrip():
    import optax
    teacher = _denoiser()
    student = _denoiser()
    opt = nnx.Optimizer(student, optax.adam(1e-3), wrt=nnx.Param)
    x0, x1_ids = make_teacher_endpoints(teacher, jax.random.key(0), _cond(), L, num_steps=4)
    assert x0.shape == (B, L, K) and x1_ids.shape == (B, L)
    loss = distill_step(student, opt, x0, x1_ids, _cond())
    assert jnp.isfinite(loss)
    gen = one_step_generate(student, jax.random.key(1), _cond(), L)
    assert gen.shape == (B, L)


def test_reflow_roundtrip():
    import optax
    model = _denoiser()
    student = _denoiser()
    opt = nnx.Optimizer(student, optax.adam(1e-3), wrt=nnx.Param)
    x0, x1 = generate_couplings(model, jax.random.key(0), _cond(), L, num_steps=4)
    assert x0.shape == (B, L, K) and x1.shape == (B, L, K)
    loss = reflow_step(student, opt, x0, x1, _cond(), jax.random.key(1))
    assert jnp.isfinite(loss)