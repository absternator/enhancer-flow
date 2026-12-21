"""Phase 4 tests: flow-map model, JVP tangent correctness, both distillation modes.

The JVP test is the important one — it checks the centerpiece tangent term
(d/dt v_theta) against finite differences, guarding the one piece of composed-AD
math the whole flow-map objective rests on.
"""

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from enhancer_flow.accel.flow_map import (
    bootstrap_distill_step, consistency_distill_step, ema_update, endpoint_consistency_step,
    flow_map_generate, lmm_distill_step,
)
from enhancer_flow.models import DenoiserDiT
from enhancer_flow.models.flow_map import (
    FlowMapDiT, apply_map, endpoint_distribution, flow_map_velocity, path_fraction, project_to_simplex,
)

L, B, K = 16, 4, 4


def _fm(seed=0):
    return FlowMapDiT(seq_len=L, d_model=32, n_blocks=2, n_heads=4, rngs=nnx.Rngs(seed))


def _teacher(seed=1):
    return DenoiserDiT(seq_len=L, d_model=32, n_blocks=2, n_heads=4, rngs=nnx.Rngs(seed))


def test_velocity_is_tangent():
    m = _fm()
    v = flow_map_velocity(m, jnp.ones((B, L, K)) / K, jnp.full((B,), 0.2),
                          jnp.full((B,), 0.8), jnp.zeros((B, 2)))
    assert jnp.allclose(v.sum(-1), 0.0, atol=1e-5)


def test_map_is_identity_at_equal_times():
    m = _fm()
    x = jax.random.dirichlet(jax.random.key(0), jnp.ones((B, L, K)))
    s = jnp.full((B,), 0.5)
    out = apply_map(m, x, s, s, jnp.zeros((B, 2)))  # t == s
    assert jnp.allclose(out, project_to_simplex(x), atol=1e-5)


def test_map_stays_on_simplex():
    m = _fm()
    x = jax.random.dirichlet(jax.random.key(0), jnp.ones((B, L, K)))
    out = apply_map(m, x, jnp.zeros((B,)), jnp.ones((B,)), jnp.zeros((B, 2)))
    assert jnp.allclose(out.sum(-1), 1.0, atol=1e-4)
    assert jnp.all(out > 0)


def test_jvp_tangent_matches_finite_difference():
    """Check the projected jump derivative against finite differences."""
    m = _fm(7)
    # Minimizing v**2 at the zero-initialized head has zero gradient.
    # Enable both a time-dependent block and the head to test a nonzero JVP.
    m.head.kernel[...] = 0.02 * jax.random.normal(jax.random.key(7), m.head.kernel.shape)
    ada = m.blocks[0].ada
    ada.kernel[...] = 0.02 * jax.random.normal(jax.random.key(8), ada.kernel.shape)
    xs = jax.random.dirichlet(jax.random.key(9), jnp.ones((B, L, K)))
    s, t, cond = jnp.full((B,), 0.3), jnp.full((B,), 0.6), jnp.zeros((B, 2))

    def jump(t_):
        return apply_map(m, xs, s, t_, cond)

    _, tangent = jax.jvp(jump, (t,), (jnp.ones_like(t),))
    eps = 2e-4
    finite_diff = (jump(t + eps) - jump(t - eps)) / (2 * eps)
    assert jnp.abs(tangent).max() > 0.01
    assert jnp.abs(tangent - finite_diff).max() < 1e-3


def test_lmm_distill_step_runs():
    student, teacher = _fm(0), _teacher(1)
    opt = nnx.Optimizer(student, optax.adam(1e-3), wrt=nnx.Param)
    x1 = jax.random.randint(jax.random.key(2), (B, L), 0, K)
    loss = lmm_distill_step(student, opt, teacher, x1, jnp.zeros((B, 2)), jax.random.key(3))
    assert jnp.isfinite(loss)


def test_consistency_distill_step_runs():
    student, target, teacher = _fm(0), _fm(0), _teacher(1)
    opt = nnx.Optimizer(student, optax.adam(1e-3), wrt=nnx.Param)
    x1 = jax.random.randint(jax.random.key(2), (B, L), 0, K)
    loss = consistency_distill_step(student, target, opt, teacher, x1,
                                    jnp.zeros((B, 2)), jax.random.key(3))
    assert jnp.isfinite(loss)
    # EMA update keeps shapes consistent
    new_t = ema_update(nnx.state(target, nnx.Param), nnx.state(student, nnx.Param))
    nnx.update(target, new_t)


def test_endpoint_consistency_step_runs():
    """The anchored endpoint/CE variant trains and stays finite."""
    student, target, teacher = _fm(0), _fm(0), _teacher(1)
    opt = nnx.Optimizer(student, optax.adam(1e-3), wrt=nnx.Param)
    x1 = jax.random.randint(jax.random.key(2), (B, L), 0, K)
    loss = endpoint_consistency_step(student, target, opt, teacher, x1,
                                     jnp.zeros((B, 2)), jax.random.key(3))
    assert jnp.isfinite(loss)
    assert float(loss) >= 0.0  # CE-based, non-negative


def test_flow_map_generate_step_counts():
    m = _fm()
    cond = jnp.zeros((B, 2))
    for nfe in (1, 2, 4):
        gen = flow_map_generate(m, jax.random.key(nfe), cond, L, num_steps=nfe)
        assert gen.shape == (B, L)
        assert jnp.all((gen >= 0) & (gen < K))


# ---------------------------------------------------------------------------
# Phase 4 full implementation: endpoint parametrization, bootstrapping, guidance.
# ---------------------------------------------------------------------------
def _fm_endpoint(seed=0):
    return FlowMapDiT(seq_len=L, d_model=32, n_blocks=2, n_heads=4,
                      parametrization="endpoint", rngs=nnx.Rngs(seed))


def test_endpoint_map_identity_at_equal_times():
    m = _fm_endpoint()
    x = jax.random.dirichlet(jax.random.key(0), jnp.ones((B, L, K)))
    s = jnp.full((B,), 0.4)
    out = apply_map(m, x, s, s, jnp.zeros((B, 2)))
    assert jnp.allclose(out, project_to_simplex(x), atol=1e-5)


def test_endpoint_map_jumps_to_endpoint_at_t1():
    """X_{s,1}(x) must equal the predicted endpoint distribution exactly."""
    m = _fm_endpoint()
    x = jax.random.dirichlet(jax.random.key(0), jnp.ones((B, L, K)))
    s = jnp.zeros((B,))
    t = jnp.ones((B,))
    jump = apply_map(m, x, s, t, jnp.zeros((B, 2)))
    endpoint = endpoint_distribution(m, x, s, t, jnp.zeros((B, 2)))
    assert jnp.allclose(jump, endpoint, atol=1e-5)


def test_endpoint_map_stays_on_simplex():
    m = _fm_endpoint()
    x = jax.random.dirichlet(jax.random.key(0), jnp.ones((B, L, K)))
    out = apply_map(m, x, jnp.zeros((B,)), jnp.ones((B,)), jnp.zeros((B, 2)))
    assert jnp.allclose(out.sum(-1), 1.0, atol=1e-4)
    assert jnp.all(out > 0)


def test_endpoint_velocity_is_tangent_and_jvp_works():
    """The endpoint map's analytic velocity is tangent and JVP-differentiable."""
    m = _fm_endpoint(3)
    x = jax.random.dirichlet(jax.random.key(1), jnp.ones((B, L, K)))
    s, t, cond = jnp.full((B,), 0.3), jnp.full((B,), 0.6), jnp.zeros((B, 2))
    v = flow_map_velocity(m, x, s, t, cond)
    assert jnp.allclose(v.sum(-1), 0.0, atol=1e-5)

    def vfun(t_):
        return flow_map_velocity(m, x, s, t_, cond)
    _, dvdt = jax.jvp(vfun, (t,), (jnp.ones_like(t),))
    assert jnp.isfinite(dvdt).all()


def test_path_fraction_endpoints():
    s = jnp.array([0.0, 0.3, 0.5])
    assert jnp.allclose(path_fraction(s, s), 0.0)          # r(s,s)=0 -> identity
    assert jnp.allclose(path_fraction(s, jnp.ones(3)), 1.0)  # r(s,1)=1 -> endpoint


def test_lmm_works_for_endpoint_param():
    """Lagrangian matching must train the endpoint map too (not just velocity)."""
    student, teacher = _fm_endpoint(0), _teacher(1)
    opt = nnx.Optimizer(student, optax.adam(1e-3), wrt=nnx.Param)
    x1 = jax.random.randint(jax.random.key(2), (B, L), 0, K)
    loss = lmm_distill_step(student, opt, teacher, x1, jnp.zeros((B, 2)), jax.random.key(3))
    assert jnp.isfinite(loss)


def test_bootstrap_step_runs_teacher_free():
    """Teacher-free self-distillation: no denoiser passed at all."""
    student, target = _fm_endpoint(0), _fm_endpoint(0)
    opt = nnx.Optimizer(student, optax.adam(1e-3), wrt=nnx.Param)
    x1 = jax.random.randint(jax.random.key(2), (B, L), 0, K)
    loss = bootstrap_distill_step(student, target, opt, x1, jnp.zeros((B, 2)),
                                  jax.random.key(3))
    assert jnp.isfinite(loss)


def test_bootstrap_reduces_semigroup_violation():
    """After a few bootstrap steps the semigroup gap X_{s,t} vs chained should
    shrink relative to a fresh untrained pair (sanity that the loss does work)."""
    student, target = _fm_endpoint(5), _fm_endpoint(5)
    opt = nnx.Optimizer(student, optax.adam(1e-3), wrt=nnx.Param)
    x1 = jax.random.randint(jax.random.key(2), (B, L), 0, K)
    cond = jnp.zeros((B, 2))
    losses = []
    key = jax.random.key(0)
    for _ in range(40):
        key, sk = jax.random.split(key)
        losses.append(float(bootstrap_distill_step(student, target, opt, x1, cond, sk)))
        nnx.update(target, ema_update(nnx.state(target, nnx.Param),
                                      nnx.state(student, nnx.Param), 0.95))
    # compare early-window vs late-window mean to smooth EMA-target nonstationarity
    early = sum(losses[:5]) / 5
    late = sum(losses[-5:]) / 5
    assert late < early, f"bootstrap loss did not decrease: {early:.4f}->{late:.4f}"


def test_guided_generation_runs_both_params():
    for ctor in (_fm, _fm_endpoint):
        m = ctor()
        cond = jnp.zeros((B, 2))
        # unguided and guided 1-step + 2-step
        for w in (None, 2.0):
            for nfe in (1, 2):
                gen = flow_map_generate(m, jax.random.key(nfe), cond, L,
                                        num_steps=nfe, cfg_weight=w)
                assert gen.shape == (B, L)
                assert jnp.all((gen >= 0) & (gen < K))


def test_guided_teacher_velocity_shapes():
    """CFG-blended teacher velocity matches the plain one's shape and stays tangent."""
    from enhancer_flow.accel.flow_map import teacher_velocity
    teacher = _teacher(1)
    x = jax.random.dirichlet(jax.random.key(0), jnp.ones((B, L, K)))
    t, cond = jnp.full((B,), 0.5), jnp.zeros((B, 2))
    v_plain = teacher_velocity(teacher, x, t, cond)
    v_guided = teacher_velocity(teacher, x, t, cond, cfg_weight=2.0)
    assert v_plain.shape == v_guided.shape == (B, L, K)
    assert jnp.abs(v_guided.sum(-1)).max() < 1e-4  # tangent


def test_mse_endpoint_cannot_minimize_by_staying_uniform():
    student, target = _fm_endpoint(0), _fm_endpoint(0)
    opt = nnx.Optimizer(student, optax.adam(1e-3), wrt=nnx.Param)
    x1 = jnp.zeros((B, L), dtype=jnp.int32)
    loss = consistency_distill_step(student, target, opt, _teacher(), x1,
                                    jnp.zeros((B, 2)), jax.random.key(3))
    assert float(loss) > 0
    assert float(jnp.linalg.norm(student.head.kernel[...])) > 0
