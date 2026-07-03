import jax
import jax.numpy as jnp
from enhancer_flow.flows.sampler import (
    project_to_simplex,
    sample_prior,
    integrate,
    generate,
)

B, L, K = 4, 8, 4


def test_project_to_simplex_normalizes_rows():
    """Rows should always sum to 1 and stay within (0, 1) after projection."""
    x = jax.random.normal(jax.random.key(0), (B, L, K))
    x = project_to_simplex(x)
    assert jnp.allclose(x.sum(-1), 1.0, atol=1e-5)
    assert jnp.all(x > 0) and jnp.all(x < 1)


def test_project_to_simplex_clips_extreme_values():
    """Values far outside [0, 1] (e.g. after an Euler overshoot) still land on the simplex."""
    x = jnp.array([[[10.0, -5.0, 0.0, 0.0]]])  # (1, 1, 4)
    x = project_to_simplex(x)
    assert jnp.allclose(x.sum(-1), 1.0, atol=1e-5)
    assert jnp.all(x > 0)  # clip(EPS) prevents any class from hitting exactly 0


def test_sample_prior_shape_and_simplex():
    """Prior draws should have the right shape and already sum to 1 per position."""
    x0 = sample_prior(jax.random.key(1), B, L, K)
    assert x0.shape == (B, L, K)
    assert jnp.allclose(x0.sum(-1), 1.0, atol=1e-5)


def test_sample_prior_is_uniform_on_average():
    """Dir(1,...,1) is uniform over the simplex, so per-class means should be ~1/K."""
    x0 = sample_prior(jax.random.key(2), 2048, 1, K)
    means = x0.mean(axis=(0, 1))
    assert jnp.allclose(means, 1.0 / K, atol=0.02)


def _zero_v_fn(x, t, cond):
    """A velocity field that never moves the state, for testing integrate() in isolation."""
    return jnp.zeros_like(x)


def test_integrate_zero_velocity_is_identity():
    """With v=0 the state should be unchanged (up to simplex projection)."""
    x0 = sample_prior(jax.random.key(3), B, L, K)
    cond = jnp.zeros((B, 2))
    x_final = integrate(_zero_v_fn, x0, cond, num_steps=10)
    assert jnp.allclose(x_final, x0, atol=1e-4)


def test_integrate_output_shape():
    x0 = sample_prior(jax.random.key(4), B, L, K)
    cond = jnp.zeros((B, 2))
    x_final = integrate(_zero_v_fn, x0, cond, num_steps=5)
    assert x_final.shape == (B, L, K)


def test_integrate_stays_on_simplex():
    """Even with a nonzero, non-tangent field, the projection keeps every step on the simplex."""

    def v_fn(x, t, cond):
        return jax.random.normal(jax.random.key(0), x.shape)

    x0 = sample_prior(jax.random.key(5), B, L, K)
    cond = jnp.zeros((B, 2))
    x_final = integrate(v_fn, x0, cond, num_steps=5)
    assert jnp.allclose(x_final.sum(-1), 1.0, atol=1e-4)


def test_integrate_euler_and_heun_agree_for_zero_velocity():
    """Euler and Heun should coincide when the velocity field is identically zero."""
    x0 = sample_prior(jax.random.key(6), B, L, K)
    cond = jnp.zeros((B, 2))
    x_euler = integrate(_zero_v_fn, x0, cond, num_steps=10, method="euler")
    x_heun = integrate(_zero_v_fn, x0, cond, num_steps=10, method="heun")
    assert jnp.allclose(x_euler, x_heun, atol=1e-5)


def test_integrate_moves_toward_target_with_constant_velocity():
    """A constant velocity pointing at one vertex should visibly increase mass there."""

    def v_fn(x, t, cond):
        target = jax.nn.one_hot(jnp.zeros(x.shape[:2], dtype=jnp.int32), K)
        return target - x  # pulls x toward the one-hot target each step

    x0 = sample_prior(jax.random.key(7), B, L, K)
    cond = jnp.zeros((B, 2))
    x_final = integrate(v_fn, x0, cond, num_steps=50)
    assert x_final[..., 0].mean() > x0[..., 0].mean()


def test_generate_full_pipeline_shape():
    """generate() should chain sample_prior -> integrate and return a valid simplex."""
    cond = jnp.zeros((B, 2))
    x_final = generate(_zero_v_fn, jax.random.key(8), cond, seq_len=L, num_steps=5)
    assert x_final.shape == (B, L, K)
    assert jnp.allclose(x_final.sum(-1), 1.0, atol=1e-4)
