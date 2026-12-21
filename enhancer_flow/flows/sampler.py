import jax
import jax.numpy as jnp
from jaxtyping import Array, Float
from typing import Callable

VOCAB_SIZE = 4
EPS = 1e-6

# ``v_fn(xt, t, cond) -> (B, L, K)``
VelocityFn = Callable[
    [Float[Array, "B L K"], Float[Array, "B"], Float[Array, "B C"]],
    Float[Array, "B L K"],
]


def project_to_simplex(x: Float[Array, "B L K"]) -> Float[Array, "B L K"]:
    """Renormalize + clip so the state stays a valid simplex point."""
    x = jnp.clip(x, EPS, 1.0 - EPS)
    return x / x.sum(axis=-1, keepdims=True)


def sample_prior(key: Array, batch_size: int, seq_len: int, num_classes: int = VOCAB_SIZE) -> Float[Array, "B L K"]:
    """Draw the t=0 prior: per-position uniform-Dirichlet ``Dir(1,...,1)``."""
    alpha = jnp.ones((batch_size, seq_len, num_classes))
    return jax.random.dirichlet(key, alpha)  # (B, L, K)


def integrate(
    v_fn: VelocityFn,
    x0: Float[Array, "B L K"],
    cond: Float[Array, "B C"],
    *,
    num_steps: int,
    method: str = "euler",
    t0: float = 0.0,
    t1: float = 1.0,
    log_concentration: bool = False,
) -> Float[Array, "B L K"]:
    """Integrate the flow ODE from ``t0`` to ``t1`` in ``num_steps`` fixed steps.

    NFE = ``num_steps`` for Euler, ``2 * num_steps`` for Heun. Report whichever
    you used; the function does not hide the cost.

    Returns the final simplex state ``x_{t1}`` (not yet argmaxed).
    """
    if num_steps < 1 or method not in ("euler", "heun"):
        raise ValueError("Use positive steps and euler or heun")
    uniform_dt = (t1 - t0) / num_steps
    if log_concentration:
        from .paths import DEFAULT_T_MAX
        # A second fixed-budget grid for the Dirichlet field. Resolve early
        # times without changing the model, path, endpoints, or call count.
        da = DEFAULT_T_MAX - 1.0
        times = jnp.expm1(jnp.linspace(jnp.log1p(t0 * da), jnp.log1p(t1 * da), num_steps + 1)) / da
        times = times.at[0].set(t0).at[-1].set(t1)

    def interval(i):
        if log_concentration:
            return times[i], times[i+1] - times[i]
        return t0 + i * uniform_dt, uniform_dt

    batch_size = x0.shape[0]

    def euler_step(x, cur_step) -> tuple[Float[Array, "B L K"], None]:
        t, dt = interval(cur_step)
        t_blk = jnp.full((batch_size,), t)
        v = v_fn(x, t_blk, cond)
        x_next = project_to_simplex(x + dt * v)
        return x_next, None

    def heun_step(x, cur_step) -> tuple[Float[Array, "B L K"], None]:
        t, dt = interval(cur_step)
        t_blk = jnp.full((batch_size,), t)
        v1 = v_fn(x, t_blk, cond)
        x_pred = project_to_simplex(x + dt * v1)
        t_blk_next = jnp.full((batch_size,), t + dt)
        v2 = v_fn(x_pred, t_blk_next, cond)
        x_next = project_to_simplex(x + dt * 0.5 * (v1 + v2))
        return x_next, None

    step = euler_step if method == "euler" else heun_step
    xs = jnp.arange(num_steps)
    x_final, _ = jax.lax.scan(step, x0, xs)  # scan (func, init, xs) -> (carry, final)
    return x_final


def generate(
    v_fn: VelocityFn,
    key: Array,
    cond: Float[Array, "B C"],
    seq_len: int,
    *,
    num_steps: int = 100,
    method="euler",
    log_concentration: bool = False,
) -> Float[Array, "B L K"]:
    """Full prior -> sample pipeline. Returns simplex states (argmax downstream)."""
    batch_size = cond.shape[0]
    x0 = sample_prior(key, batch_size, seq_len)  # (B, L, K)
    return integrate(v_fn, x0, cond, num_steps=num_steps, method=method, log_concentration=log_concentration)
