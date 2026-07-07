import jax
import jax.numpy as jnp
import pytest

from enhancer_flow.config import Config
from enhancer_flow.training.training import make_cond_drop_mask


def test_unconditional_always_uses_null_condition():
    cfg = Config(conditional=False, cond_drop_prob=0.0)
    mask = make_cond_drop_mask(cfg, 4, jax.random.key(0))

    assert mask is not None
    assert mask.dtype == jnp.bool_
    assert bool(jnp.all(mask))


def test_conditional_without_dropout_keeps_conditions():
    cfg = Config(conditional=True, cond_drop_prob=0.0)

    assert make_cond_drop_mask(cfg, 4, None) is None


def test_conditional_eval_keeps_conditions_with_dropout_configured():
    cfg = Config(conditional=True, cond_drop_prob=0.15)

    assert make_cond_drop_mask(cfg, 4, None, training=False) is None


def test_conditional_training_dropout_requires_rng():
    cfg = Config(conditional=True, cond_drop_prob=0.15)

    with pytest.raises(ValueError):
        make_cond_drop_mask(cfg, 4, None)
