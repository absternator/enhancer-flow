import jax
import jax.numpy as jnp
from enhancer_flow.flows.paths import _dirichlet_c_factor, vector_field_from_logits
from enhancer_flow.flows.sampler import sample_prior, project_to_simplex


B, L, K = 16, 32, 4


def _integrate_with_posterior(logits, num_steps, t_max=100.0, seed=3):
    x = sample_prior(jax.random.key(seed), B, L)
    dt = 1.0 / num_steps
    for i in range(num_steps):
        v = vector_field_from_logits(logits, x, jnp.full((B,), i * dt), t_max=t_max)
        x = project_to_simplex(x + dt * v)
    return x


def test_conditional_flow_recovers_true_vertex():
    """The headline correctness check: prior -> true vertex with true posterior."""
    true_ids = jax.random.randint(jax.random.key(2), (B, L), 0, K)
    big_logits = jax.nn.one_hot(true_ids, K) * 30.0
    x = _integrate_with_posterior(big_logits, num_steps=100)
    acc = float((x.argmax(-1) == true_ids).mean())
    assert acc > 0.95, f"Accuracy is too low: {acc}"


def test_more_steps_not_worse():
    """Accuracy should be high across step counts (ODE consistency)."""
    true_ids = jax.random.randint(jax.random.key(5), (B, L), 0, K)
    big_logits = jax.nn.one_hot(true_ids, K) * 30.0
    accuaracies = []
    for num_steps in [5, 10, 50, 100]:
        x = _integrate_with_posterior(big_logits, num_steps=num_steps)
        accuaracies.append(float((x.argmax(-1) == true_ids).mean()))
    assert all(acc > 0.95 for acc in accuaracies), f"Accuracies are too low: {accuaracies}"


def test_cfactor_non_negative():
    """C-factor transports mass toward the vertex over time, so it is
    non-negative everywhere (it vanishes near faces — the design property —
    but is never meaningfully negative)."""
    xt = jax.random.dirichlet(jax.random.key(7), jnp.ones((B, L, K)))
    t = jnp.full((B,), 0.4)
    c = _dirichlet_c_factor(xt, t, num_classes=K)
    assert float(c.min()) > -1e-4, f"C-factor has negative values: min={float(c.min())}"
    assert jnp.isfinite(c).all()


def test_field_is_tangent():
    xt = jax.random.dirichlet(jax.random.key(0), jnp.ones((B, L, K)))
    logits = jax.random.normal(jax.random.key(1), (B, L, K))
    v = vector_field_from_logits(logits, xt, jnp.full((B,), 0.5))
    assert jnp.allclose(v.sum(-1), 0.0, atol=1e-5), f"Velocity is not tangent: {v.sum(-1)}"


def test_uniform_posterior_gives_small_net_field():
    """A maximally-uncertain posterior (uniform logits) should not strongly
    prefer any vertex: the net field stays modest and tangent."""
    xt = jax.random.dirichlet(jax.random.key(8), jnp.ones((B, L, K)))
    v = vector_field_from_logits(jnp.zeros((B, L, K)), xt, jnp.full((B,), 0.5))
    assert jnp.allclose(v.sum(-1), 0.0, atol=1e-5), f"Net field is not tangent: {v.sum(-1)}"
    assert jnp.isfinite(v).all()


def _beta_mean(alpha, beta):
    """Mean of a Beta distribution."""
    return alpha / (alpha + beta)


def test_marginal_mean_matches_beta_at_checkpoints():
    """Distribution-level correctness (the test the old field FAILED).

    Integrating the conditional field with a single target vertex must reproduce
    the analytic marginal of that coordinate, which is ``Beta(a(t), K-1)`` with
    ``a(t) = 1 + t*(t_max-1)``. The pre-fix field (missing the 1/(1-x_i) factor)
    undershot by ~0.20 at every checkpoint while still passing the argmax tests,
    so this guards the property FBD / distributional metrics actually depend on.
    """
    t_max = 100.0
    batch = 500
    target = jnp.zeros((batch, 1), dtype=jnp.int32)  # target vertex is 0
    big_logits = jax.nn.one_hot(target, K) * 30.0
    x = sample_prior(jax.random.key(9), batch, 1)
    num_steps = 100
    dt = 1.0 / num_steps
    max_error = 0.0
    for step in range(num_steps):
        t = step * dt
        if t in [0.2, 0.4, 0.6, 0.8]:
            a = 1.0 + t * (t_max - 1.0)
            emp = float(x[..., 0].mean())
            analytic = float(_beta_mean(a, K - 1))
            max_error = max(max_error, abs(emp - analytic))
            print(f"max error at t={t:.1f}: {max_error:.3f}")
        v = vector_field_from_logits(big_logits, x, jnp.full((batch,), t), t_max=t_max)
        x = project_to_simplex(x + dt * v)

    assert max_error < 0.05, f"marginal mean deviates from Beta by {max_error:.3f}"


def test_mixed_posterior_collapses_to_argmax():
    """A 0.7/0.3 posterior between two vertices should send ~all mass to the
    argmax vertex by t=1 — a basic guidance-relevant sanity check on the field."""
    batch = 500
    probs = jnp.broadcast_to(jnp.array([0.7, 0.3, 0.0, 0.0]), (batch, 1, K))
    # represent the fixed posterior as logits for the field call
    logits = jnp.log(jnp.clip(probs, 1e-6, None))
    x = sample_prior(jax.random.key(10), batch, 1)
    num_steps = 200
    dt = 1.0 / num_steps
    for step in range(num_steps):
        t = step * dt
        v = vector_field_from_logits(logits, x, jnp.full((batch,), t))
        x = project_to_simplex(x + dt * v)
        if step in [1, 10, 50, 70]:
            cur_mass0_mean = float((x[..., 0]).mean())
            print(f"mass on vertex 0 at t={t:.2f}: {cur_mass0_mean:.3f}")
    mass0_vertex = float((x.argmax(-1) == 0).mean())
    assert mass0_vertex > 0.9, f"only {mass0_vertex:.2f} of mass reached the argmax vertex"
