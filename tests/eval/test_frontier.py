import json

import numpy as np
import pytest

from enhancer_flow.eval.frontier import (
    aggregate_rows, build_result, effective_nfe, normalize_cfg, run_smoke,
)
from enhancer_flow.eval.metrics import nfe_quality_frontier


# --- one NFE convention for every method ------------------------------------

def test_effective_nfe_counts_cfg_passes():
    assert effective_nfe(10, None) == 10
    assert effective_nfe(10, 1.0) == 10   # w=1 IS the conditional model: sampled unguided
    assert effective_nfe(10, 2.0) == 20   # cond + uncond pass per step
    assert effective_nfe(1, 0.0) == 2


def test_normalize_cfg():
    assert normalize_cfg(None) is None and normalize_cfg(1.0) is None
    assert normalize_cfg(3) == 3.0


# --- aggregation -------------------------------------------------------------

def _row(seed, fbd, mae, method="dirichlet_ode", nfe=10, steps=10):
    return {"method": method, "nfe": nfe, "steps": steps, "guided": False, "cfg_weight": None,
            "seed": seed, "fbd": fbd, "on_target_mae": mae, "gc_mean": 0.5, "wall_s": 0.1,
            "kmer_js": {3: 0.1 * (seed + 1), 4: 0.2}}


def test_aggregate_mean_std_and_grouping():
    rows = [_row(0, 1.0, 0.2), _row(1, 3.0, 0.4), _row(0, 5.0, 0.5, nfe=2, steps=2)]
    pts = {p["nfe"]: p for p in aggregate_rows(rows)}
    assert set(pts) == {10, 2}
    p = pts[10]
    assert p["n_seeds"] == 2 and p["fbd"] == pytest.approx(2.0)
    assert p["fbd_std"] == pytest.approx(np.std([1.0, 3.0], ddof=1))
    assert p["kmer_js"][3] == pytest.approx(0.15)
    assert pts[2]["n_seeds"] == 1 and pts[2]["fbd_std"] == 0.0   # no NaN for one seed


def test_build_result_is_json_serializable_with_pareto():
    res = build_result([_row(0, 1.0, 0.2), _row(0, 0.5, 0.2, nfe=20, steps=20)], {"n": 4})
    json.dumps(res)
    assert res["pareto_minus_fbd"] == [(10, -1.0), (20, -0.5)]
    assert "nfe_convention" in res["meta"]


def test_pareto_drops_dominated_tie_at_equal_nfe():
    # at NFE=2 the worse point must not survive just because it sorts first
    front = nfe_quality_frontier([(2, -3.0), (2, -1.0), (5, -0.5)])
    assert front == [(2, -1.0), (5, -0.5)]


# --- end to end (random models, CPU) ----------------------------------------

def test_smoke_runs_and_writes_json(tmp_path):
    out = tmp_path / "f.json"
    run_smoke(out)
    data = json.loads(out.read_text())
    assert len(data["points"]) == 6 and len(data["runs"]) == 12
    assert all(p["n_seeds"] == 2 for p in data["points"])


# --- plotting ----------------------------------------------------------------

def test_plot_style_prefix_and_render(tmp_path):
    pytest.importorskip("matplotlib")
    from enhancer_flow.eval.plot_frontier import _demo_data, _style, plot_frontier

    assert _style("flow_map_endpoint")["color"] == _style("flow_map")["color"]
    assert "endpoint" in _style("flow_map_endpoint")["label"]
    assert _style("totally_new")["color"] == "#555555"

    out = plot_frontier(_demo_data(), tmp_path / "p.png")
    assert out.exists() and out.stat().st_size > 5_000

    # old single-seed JSON (no *_std / guided / n_seeds) must still plot
    old = {"points": [{"method": "dirichlet_ode", "nfe": n, "fbd": f}
                      for n, f in [(1, 3.0), (10, 1.0), (100, 0.5)]]}
    assert plot_frontier(old, tmp_path / "old.png").exists()


def test_plot_uses_stored_pareto(tmp_path):
    pytest.importorskip("matplotlib")
    from enhancer_flow.eval.plot_frontier import _front_xy

    pts = [{"method": "m", "nfe": 1, "fbd": 2.0}, {"method": "m", "nfe": 5, "fbd": 1.0}]
    assert _front_xy({"points": pts, "pareto_minus_fbd": [[3, -9.0]]}, pts) == [(3.0, 9.0)]
    assert _front_xy({"points": pts}, pts) == [(1, 2.0), (5, 1.0)]


def test_unseen_indices_filters_duplicates_and_seen_pairs():
    from enhancer_flow.eval.frontier import unseen_indices

    train = [[1., 2.]]
    test = [[1., 2.], [2., 1.], [2., 1.], [3., 4.]]
    assert unseen_indices(train, test, 2, 10).tolist() == [1, 3]
