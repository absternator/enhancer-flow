"""Regression checks for the paper evaluation and numerical field."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import betainc, betaincc
from scipy.stats import beta

from enhancer_flow.data import make_synthetic
from enhancer_flow.eval.frontier import aggregate_rows, build_result, mae_references, read_run_config
from enhancer_flow.eval.metrics import control_metrics
from enhancer_flow.flows.discrete_fm import dfm_sample
from enhancer_flow.flows.guidance import make_plain_velocity
from enhancer_flow.flows.paths import _dirichlet_c_factor
from enhancer_flow.flows.sampler import integrate
from enhancer_flow.oracle.train import _eval_pearson
from enhancer_flow.train import evaluate_dataset


def test_c_factor_matches_double_precision_across_tails():
    # Differentiate the smaller tail, so the independent SciPy reference
    # never subtracts two numbers rounded to 1.
    x = np.array([0.01, 0.1, 0.25, 0.5, 0.8, 0.9, 0.99, 0.9999], dtype=np.float32).astype(float)
    a = np.array([1.0, 2.0, 5.0, 20.0, 50.0, 100.0])[:, None]
    h = 1e-5
    deriv = np.where(
        betainc(a, 3, x) < 0.5,
        betainc(a + h, 3, x) - betainc(a - h, 3, x),
        betaincc(a - h, 3, x) - betaincc(a + h, 3, x),
    ) / (2 * h)
    exact = -99 * deriv / beta.pdf(x, a, 3)
    result = _dirichlet_c_factor(jnp.asarray(x)[None, None, :], jnp.asarray((a[:, 0] - 1) / 99))
    np.testing.assert_allclose(np.asarray(result)[:, 0], exact, rtol=2e-5, atol=1e-8)


def test_shuffled_mae_is_exact_permutation_expectation():
    x = np.array([[0.0, 0.0], [1.0, -1.0], [2.0, -4.0]])
    y = x + 0.1
    expected = np.mean([np.abs(x - y[list(idx)]).mean() for idx in itertools.permutations(range(3))])
    scores = control_metrics(x, y)
    assert scores["pairing_gain"] == pytest.approx(expected - 0.1)
    assert mae_references(x, y, 3)["random_real"] == pytest.approx(expected)
    assert mae_references(x, y, 3)["paired_real"] == pytest.approx(0.1)
    assert "best_n_real" not in mae_references(x, y, 3)
    assert "pairing_gain" not in control_metrics(x, y[0])
    with pytest.raises(ValueError):
        mae_references(x, y[:2], 3)


def test_pareto_includes_control_tradeoff_and_rejects_duplicate_seeds():
    rows = [
        {"method": name, "seed": 1, "nfe": cost, "fbd": d, "on_target_mae": err}
        for name, cost, d, err in [("a", 1, 1, 3), ("b", 2, 2, 1), ("c", 3, 2, 2)]
    ]
    assert [p["method"] for p in build_result(rows)["pareto_nfe_fbd_mae"]] == ["a", "b"]
    with pytest.raises(ValueError, match="Duplicate"):
        aggregate_rows(rows + rows)


def test_validation_uses_last_partial_batch():
    ds = make_synthetic(5, 16)
    ds.conditions[:] = np.arange(5)[:, None]
    avg = evaluate_dataset(None, lambda m, x, c, k: c.mean(), ds, 4, jax.random.key(0))
    assert avg == pytest.approx(2.0)
    sizes = []

    def model(x, train):
        sizes.append(len(x))
        return jnp.zeros((len(x), 2))

    _eval_pearson(model, ds, 4)
    assert sizes == [4, 1]
    with pytest.raises(ValueError):
        next(ds.iter_batches(6))


def test_dfm_resolves_masks_within_budget():
    def model(xt, t, c):
        return jnp.zeros_like(xt)

    with jax.disable_jit():
        from unittest.mock import Mock

        wrapped = Mock(side_effect=model)
        ids = dfm_sample(wrapped, jax.random.key(4), jnp.zeros((3, 2)), 8, num_steps=3)
    assert wrapped.call_count == 3
    assert jnp.all(ids < 4)


def test_missing_config_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_run_config(tmp_path)


def test_unconditional_inference_uses_null():
    def net(x, t, c, cond_drop):
        assert bool(jnp.all(cond_drop))
        return jnp.zeros_like(x)

    make_plain_velocity(net, unconditional=True)(jnp.full((2, 4, 4), 0.25), jnp.zeros(2), jnp.zeros((2, 2)))


@pytest.mark.parametrize("method", ["euler", "heun"])
def test_log_grid_integrates_same_interval(method):
    x = jnp.full((1, 2, 4), 0.25)
    velocity = jnp.array([0.1, 0.0, 0.0, -0.1])
    result = integrate(
        lambda x, t, c: velocity,
        x,
        jnp.zeros((1, 2)),
        num_steps=4,
        method=method,
        t0=0.1,
        t1=0.9,
        log_concentration=True,
    )
    np.testing.assert_allclose(result, x + 0.8 * velocity, atol=1e-6)


@pytest.mark.parametrize("split", ["val", "test"])
def test_real_mode_pairs_requested_subset_and_filters_unsupervised_jumps(monkeypatch, tmp_path, split):
    from enhancer_flow.config import Config
    from enhancer_flow.data import deepstarr
    from enhancer_flow.eval import frontier

    splits = {
        name: make_synthetic(n=size, seq_len=16, seed=size) for name, size in (("train", 16), ("val", 12), ("test", 10))
    }
    monkeypatch.setattr(deepstarr, "load_deepstarr", lambda *args, **kwargs: splits)
    teacher = Config(seq_len=16, conditional=True)
    student = Config(seq_len=16, conditional=True, mode="consistency", teacher_dir="teacher")
    monkeypatch.setattr(frontier, "load_denoiser", lambda path: (None, teacher))
    monkeypatch.setattr(frontier, "load_flow_map", lambda path: (object(), student))
    monkeypatch.setattr(frontier, "load_oracle", lambda *args: object())
    monkeypatch.setattr(frontier, "oracle_outputs", lambda model, ids: (ids[:, :2].astype(float), ids[:, :3]))
    monkeypatch.setattr(frontier, "_ode_ids", lambda model, key, c, **kw: jnp.zeros((len(c), 16), dtype=int))
    monkeypatch.setattr(frontier, "_flow_map_ids", lambda model, key, c, **kw: jnp.ones((len(c), 16), dtype=int))
    out = tmp_path / "results.json"
    frontier.main(
        [
            "--ckpt",
            "teacher",
            "--flow_map",
            "student",
            "--split",
            split,
            "--cond_mode",
            "real",
            "--n",
            "4",
            "--n_real",
            "6",
            "--seeds",
            "0",
            "--nfe",
            "2",
            "--cfg_weight",
            "2",
            "--also_plain",
            "--progress",
            str(tmp_path / "runs.jsonl"),
            "--out",
            str(out),
        ]
    )
    import json

    result = json.loads(out.read_text())
    assert [json.loads(line) for line in (tmp_path / "runs.jsonl").read_text().splitlines()] == result["runs"]
    assert result["meta"]["n_real"] == 6
    assert result["mae_floors"]["n_real"] == 4
    idx = result["meta"]["condition_indices"]
    assert result["meta"]["split"] == split
    assert ("val_vs_test_fbd" in result["references"]) == (split == "test")
    test = splits[split]
    expected = np.abs(test.indices[idx, :2] - test.conditions[idx]).mean()
    assert result["mae_floors"]["paired_real"] == pytest.approx(expected)
    assert {(p["method"], p["nfe"]) for p in result["points"]} == {
        ("flow_map_consistency_endpoint", 1),
        ("dirichlet_ode_plain", 2),
        ("dirichlet_ode", 4),
    }


def test_solver_merge_detects_unpaired_rows():
    pytest.importorskip("matplotlib")
    from enhancer_flow.eval.audit import comparison

    meta = dict(field="legacy", ckpt="teacher", seed=0, seeds=[0], condition_indices=[1, 2])
    with pytest.raises(ValueError, match="condition_indices"):
        comparison(dict(meta=meta, runs=[]), dict(meta=dict(meta, condition_indices=[2, 1])))


def test_legacy_plain_split_matches_scan():
    from flax import nnx
    from enhancer_flow.eval.frontier import _legacy_plain_ids, _ode_ids
    from enhancer_flow.models.denoiser import DenoiserDiT

    model = DenoiserDiT(seq_len=16, d_model=16, n_heads=2, n_blocks=1, rngs=nnx.Rngs(0))
    key, cond = jax.random.key(7), jnp.zeros((4, 2))
    split = _legacy_plain_ids(model, key, cond, seq_len=16, num_steps=3)
    fused = _ode_ids(
        model,
        key,
        cond,
        seq_len=16,
        num_steps=3,
        cfg_weight=None,
        guidance_space="velocity",
        legacy=True,
        unconditional=False,
        log_concentration=False,
    )
    np.testing.assert_array_equal(split, fused)


def test_comparison_preserves_guidance_metadata_and_excludes_untrained_jumps():
    pytest.importorskip("matplotlib")
    from enhancer_flow.eval.audit import comparison

    meta = dict(
        field="legacy",
        ckpt="teacher",
        seed=0,
        seeds=[0],
        condition_indices=None,
        n=4,
        oracle_dir="first",
        second_oracle_dir="second",
        oracle_variant=1,
        cond_mode="target",
        cfg_weight=2.0,
        guidance_space="velocity",
        target=[0.1, 0.3],
        n_real=10,
        units="standardized",
        ode_weights={"dirichlet_ode": 2.0},
    )
    row = dict(method="dirichlet_ode", steps=2, nfe=4, cfg_weight=2.0, seed=0, fbd=0.5, on_target_mae=1.0)
    invalid = dict(row, method="flow_map_endpoint_velocity")
    raw = dict(meta=meta, runs=[row, invalid], references={}, mae_floors={})
    solver = dict(meta=dict(meta, field="analytic"), runs=[row, dict(row, method="dirichlet_ode_log_grid")])
    result = comparison(raw, solver)
    assert result["meta"]["removed_nonterminal_runs"] == 1
    assert len(result["meta"]["ode_weights"]) == 3
    assert len(meta["ode_weights"]) == 1
    assert {p["method"] for p in result["points"]} == set(result["meta"]["ode_weights"])
    with pytest.raises(ValueError, match="seed IDs"):
        comparison(dict(raw, runs=[dict(row, seed=7)]))
