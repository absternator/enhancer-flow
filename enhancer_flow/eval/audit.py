"""Verify the December replay and build the comparison from raw per-seed results.

Run after slurm/audit_{frontier,solver}.sbatch complete, from the repository root.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .frontier import build_result, load_oracle, oracle_outputs, write_result
from .plot_frontier import plot_frontier


def read(path):
    return json.loads(Path(path).read_text())


def verify_replay(original, replay):
    """Compare samples by identity, ignoring hardware-dependent timings."""

    def keyed(data):
        rows = {(r["method"], r["steps"], r["seed"]): r for r in data["runs"]}
        if len(rows) != len(data["runs"]):
            raise ValueError("Repeated run in replay")
        return rows

    before, after = keyed(original), keyed(replay)
    if before.keys() != after.keys():
        raise ValueError("Replay has a different set of sampling runs")
    for field in (
        "target",
        "n",
        "seeds",
        "n_real",
        "ckpt",
        "distilled",
        "flow_map",
        "oracle_dir",
        "oracle_variant",
        "cfg_weight",
        "cond_mode",
    ):
        if original["meta"][field] != replay["meta"][field]:
            raise ValueError(f"Incompatible replay setting {field}")
    diffs = {}
    for metric in ("fbd", "on_target_mae", "gc_mean", "nfe", "wall_s"):
        diffs[metric] = max(abs(before[key][metric] - after[key][metric]) for key in before)
    diffs["kmer_js"] = max(
        abs(before[key]["kmer_js"][k] - after[key]["kmer_js"][k]) for key in before for k in before[key]["kmer_js"]
    )
    for field in ("random_real", "best_n_real"):
        diffs[field] = abs(original["mae_floors"][field] - replay["mae_floors"][field])
    return {"n_runs": len(before), "n_points": len(original["points"]), "max_absolute_difference": diffs}


def comparison(data, solver=None):
    """Keep terminal-only objectives at one jump and label sampler provenance."""
    meta = dict(data["meta"])
    meta["ode_weights"] = dict(meta.get("ode_weights", {}))
    terminal = ("flow_map_consistency_", "flow_map_endpoint_")
    rows = [r for r in data["runs"] if not (r["method"].startswith(terminal) and r["steps"] != 1)]
    meta["removed_nonterminal_runs"] = len(data["runs"]) - len(rows)
    meta["teacher_fields"] = {"dirichlet_ode": meta["field"], "dirichlet_ode_plain": meta["field"]}
    if solver is not None:
        for key in (
            "ckpt",
            "seed",
            "seeds",
            "condition_indices",
            "n",
            "oracle_dir",
            "second_oracle_dir",
            "oracle_variant",
            "cond_mode",
            "cfg_weight",
            "guidance_space",
            "target",
            "n_real",
            "units",
        ):
            if meta[key] != solver["meta"][key]:
                raise ValueError(f"Solver reference mismatch in {key}")
        if solver["meta"]["field"] != "analytic":
            raise ValueError("Expected the analytic solver check")
        for row in solver["runs"]:
            name = {"dirichlet_ode": "dirichlet_ode_analytic", "dirichlet_ode_log_grid": "dirichlet_ode_log_grid"}[
                row["method"]
            ]
            rows.append(dict(row, method=name))
            meta["teacher_fields"][name] = "analytic"
            meta["ode_weights"][name] = row["cfg_weight"]
        meta["field"] = "see teacher_fields"
    if {r["seed"] for r in rows} != set(meta["seeds"]):
        raise ValueError("Mismatched sampling seed IDs")
    result = build_result(rows, meta)
    for p in result["points"]:
        if p["n_seeds"] != len(meta["seeds"]):
            raise ValueError(f"Incomplete sampling for {p['method']}")
    return dict(result, references=data["references"], mae_floors=data["mae_floors"])


def write_csv(data, path):
    rows = []
    for point in data["points"]:
        row = dict(point)
        row.update({f"js_{k}mer": v for k, v in row.pop("kmer_js").items()})
        rows.append(row)
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def condition_check(meta, data_dir):
    """Activity-only nulls for exactly the requests in the held-out experiment."""
    from ..data.deepstarr import _read_activity

    root = Path(data_dir) / "deepstarr"
    train = _read_activity(root / "Sequences_activity_Train.txt")
    test = _read_activity(root / "Sequences_activity_Test.txt")
    mean = train.mean(axis=0)
    std = train.std(axis=0) + 1e-8
    indices = np.asarray(meta["condition_indices"])
    if meta["cond_mode"] != "real" or indices.shape != (meta["n"],):
        raise ValueError("Expected one test index per requested activity pair")
    targets = (test[indices] - mean) / std
    median = np.median((train - mean) / std, axis=0)
    return {
        "train_median": median.tolist(),
        "train_median_mae": float(np.abs(targets - median).mean()),
        "train_mean_mae": float(np.abs(targets).mean()),
        "test_subset_median_mae": float(np.abs(targets - np.median(targets, axis=0)).mean()),
        "unique_requested_pairs": len(np.unique(targets, axis=0)),
        "requested_pearson": float(np.corrcoef(targets.T)[0, 1]),
    }


def retrieval_check(meta, data_dir):
    """Check selection optimism using the other scorer and measured test labels."""
    from ..data.deepstarr import load_deepstarr
    from .metrics import fbd

    test = load_deepstarr(data_dir, download=False)["test"]
    if meta["cond_mode"] != "target" or meta["n_real"] != len(test):
        raise ValueError("This check expects a single target and a full test reference")
    target = np.asarray(meta["target"])
    n = meta["n"]
    scores = {"measured": test.conditions}
    for variant, path in (
        (meta["oracle_variant"], meta["oracle_dir"]),
        (1 - meta["oracle_variant"], meta["second_oracle_dir"]),
    ):
        oracle = load_oracle(path, test.seq_len, variant)
        scores[f"v{variant}"], features = oracle_outputs(oracle, test.indices.astype(np.int32))
        if variant == meta["oracle_variant"]:
            embeddings = features
    errors = {k: np.abs(pred - target).mean(axis=1) for k, pred in scores.items()}
    by_selector = {"all": np.arange(len(test))}
    by_selector.update({k: np.argsort(err, kind="stable")[:n] for k, err in errors.items()})
    result = {}
    for selector, idx in by_selector.items():
        result[selector] = {
            **{k: float(err[idx].mean()) for k, err in errors.items()},
            "gc_mean": float(np.isin(test.indices[idx], [1, 2]).mean()),
            "fbd_to_full_test": fbd(embeddings[idx], embeddings) if selector != "all" else 0.0,
            "rows": len(idx),
        }
    return result


def plot_summary(real, fixed, path):
    """One-step students and fixed-budget baselines, same row across both tasks."""
    import matplotlib.pyplot as plt

    ink, muted = "#142d3d", "#526776"
    groups = [
        (
            "One-pass students",
            "#00796b",
            [
                ("Distillation", "distilled_1step", 1),
                ("Reflow", "reflow_1step", 1),
                ("LMM / velocity", "flow_map_lmm_velocity", 1),
                ("LMM / endpoint", "flow_map_lmm_endpoint", 1),
                ("CE / velocity", "flow_map_endpoint_velocity", 1),
                ("CE / endpoint", "flow_map_endpoint_endpoint", 1),
                ("MSE / velocity", "flow_map_consistency_velocity", 1),
                ("MSE / endpoint", "flow_map_consistency_endpoint", 1),
                ("Bootstrap / velocity", "flow_map_bootstrap_velocity", 1),
                ("Bootstrap / endpoint", "flow_map_bootstrap_endpoint", 1),
            ],
        ),
        (
            "Discrete baselines",
            "#4355a0",
            [
                (name, key, n)
                for name, key in [("Discrete FM", "dfm"), ("Masked diffusion", "diffusion")]
                for n in (1, 4, 20, 100)
            ]
            + [("Autoregressive", "ar", 249)],
        ),
        (
            "Teacher, legacy field",
            "#b45309",
            [
                ("ODE, w = 1", "dirichlet_ode_plain", 100),
                ("ODE, w = 2", "dirichlet_ode", 200),
            ],
        ),
        (
            "Teacher, analytic field",
            "#8c4255",
            [
                ("Uniform, w = 2", "dirichlet_ode_analytic", 40),
                ("Log grid, w = 2", "dirichlet_ode_log_grid", 40),
                ("Uniform, w = 2", "dirichlet_ode_analytic", 200),
                ("Log grid, w = 2", "dirichlet_ode_log_grid", 200),
            ],
        ),
    ]
    for field in ("n", "seeds", "ckpt", "oracle_dir", "oracle_variant", "checkpoints"):

        def shared(d):
            value = d["meta"][field]
            if field == "checkpoints":
                # Legacy YAML sidecars have different filenames in the two jobs.
                return {k: {a: b for a, b in v.items() if a != "config"} for k, v in value.items()}
            return value

        if shared(real) != shared(fixed):
            raise ValueError(f"Different {field} for the two condition modes")
    lookup = [{(p["method"], p["nfe"]): p for p in d["points"]} for d in (real, fixed)]
    columns = [
        ("FBD  ↓", "fbd", 0),
        ("Oracle MAE  ↓", "on_target_mae", 0),
        ("Pairing gain  ↑", "pairing_gain", 0),
        ("Oracle MAE  ↓", "on_target_mae", 1),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(13.6, 11), gridspec_kw={"width_ratios": [1.35, 1, 1, 1, 1]})
    fig.subplots_adjust(left=0.035, right=0.946, top=0.845, bottom=0.115, wspace=0.46)
    fig.text(0.035, 0.95, "Sampling cost and activity control on DeepSTARR", size=18, color=ink, weight="bold")
    fig.text(
        0.035,
        0.913,
        "December checkpoints    /    512 samples per seed    /    Mean ± SD across three sampling seeds",
        color=muted,
        size=11,
    )
    for ax, title in [(axes[1], "Held-out activity pairs"), (axes[4], "Fixed target (1.5, −1)")]:
        fig.text(ax.get_position().x0, 0.876, title, weight="bold", color=ink, size=11)
    axes[0].axis("off")
    axes[0].set_title("Method", loc="left", fontsize=10, color=muted)
    axes[0].set_title("NFE", loc="right", fontsize=10, color=muted)
    for ax, (title, field, _) in zip(axes[1:], columns):
        ax.set_title(title, fontsize=10, color=muted, loc="left")
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=muted, labelsize=8, length=0)
        ax.grid(axis="x", color="#dce6eb", linewidth=0.7)
        ax.margins(x=0.09)
        if field == "fbd":
            ax.set_xscale("log")
        if field == "pairing_gain":
            ax.axvline(0, color=muted, linewidth=0.8, linestyle="--")
    y = 0
    for name, color, items in groups:
        for ax in axes:
            ax.axhspan(y - 0.46, y + 0.46, color="#edf3f6", zorder=0)
        axes[0].text(0, y, name, weight="bold", color=color, va="center", size=10)
        for label, key, nfe in items:
            y += 1
            axes[0].text(0, y, label, va="center", color=ink, size=9)
            axes[0].text(1, y, str(nfe), va="center", ha="right", color=muted, size=9)
            for ax, (_, field, dataset) in zip(axes[1:], columns):
                point = lookup[dataset][key, nfe]
                value = point[field]
                ax.errorbar(
                    value, y, xerr=point[field + "_std"], fmt="o", color=color, ms=4.8, elinewidth=1.2, capsize=2
                )
                ax.text(
                    1.03, y, f"{value:.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=ink
                )
        y += 1.2
    for ax in axes:
        ax.set_ylim(y - 0.4, -0.55)
    fig.text(
        0.035,
        0.052,
        "Pairing gain is shuffled-target MAE minus paired MAE. Positive values indicate that matching outputs to their own requests helps.",
        color=muted,
        fontsize=9.5,
    )
    fig.text(
        0.035,
        0.029,
        "FBD uses the full test reference and a logarithmic axis. Each guided ODE step counts twice. All activity scores use oracle v1.",
        color=muted,
        fontsize=9.5,
    )
    for suffix in (".png", ".pdf"):
        fig.savefig(path.with_suffix(suffix), dpi=180, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("runs/audit"))
    ap.add_argument("--original", type=Path, default=Path("runs/frontier_w2.json"))
    ap.add_argument("--retrieval", action="store_true", help="also cross-score real-data retrieval")
    ap.add_argument("--data_dir", default="data_cache")
    a = ap.parse_args()
    replay = a.root / "replay.json"
    if replay.exists():
        diff = verify_replay(read(a.original), read(replay))
        print(diff)
        write_result(diff, a.root / "replay_check.json")
    comparisons = {}
    for mode in ("target", "real"):
        raw = read(a.root / f"frontier_w2_{mode}.json")
        solver = read(a.root / f"solver_{mode}.json")
        data = comparison(raw, solver)
        if mode == "real":
            data["references"]["condition_check"] = condition_check(data["meta"], a.data_dir)
        if mode == "target" and a.retrieval:
            retrieval = retrieval_check(data["meta"], a.data_dir)
            write_result(retrieval, a.root / "retrieval.json")
            data["references"]["retrieval_by_selector"] = retrieval
        prefix = a.root / f"comparison_{mode}"
        write_result(data, prefix.with_suffix(".json"))
        write_csv(data, prefix.with_suffix(".csv"))
        plot_frontier(data, prefix.with_suffix(".png"))
        comparisons[mode] = data
    plot_summary(comparisons["real"], comparisons["target"], a.root / "summary")


if __name__ == "__main__":
    main()
