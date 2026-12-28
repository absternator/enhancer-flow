"""Check the archived benchmark summaries and rebuild the coordinate table."""

from pathlib import Path

import numpy as np
import pandas as pd

GEN = Path(__file__).resolve().parent / "generated"


def bounds():
    df = pd.read_csv(GEN / "coordinates.csv")
    key = ["method", "nfe", "training_seed", "draw", "scorer"]
    assert not df.duplicated(key).any() and len(df) == 846
    real = pd.read_csv(GEN / "real.csv").set_index(["method", "nfe"])
    for prefix in ("", "secondary_"):
        mae = real[prefix + "on_target_mae"]
        np.testing.assert_allclose(mae, (real[prefix + "dev_mae"] + real[prefix + "hk_mae"]) / 2, atol=1e-6)
        np.testing.assert_allclose(real[prefix + "pairing_gain"], real[prefix + "shuffled_mae"] - mae, atol=1e-9)
        costs = np.column_stack((real.index.get_level_values("nfe"), real.fbd, mae))
        assert sum(not ((costs <= z).all(1) & (costs < z).any(1)).any() for z in costs) == 8
    for k in ("dev", "hk"):
        exact = df[k + "_observed"]
        assert exact.isna().equals(df.training_seed.eq(69))
        assert (exact - df[k + "_floor"]).min() >= -1e-5
        df[k] = exact.fillna(df[k + "_floor"])
    summary = df.groupby(["method", "nfe", "scorer"]).mean(numeric_only=True)
    one = summary.xs(1, level="nfe")
    for suffix, n in [("_floor", 1), ("", 8)]:
        assert (one[["dev" + suffix, "hk" + suffix]].unstack().min(axis=1) > 0).sum() == n
    labels = [
        "Distillation",
        "Reflow",
        "Discrete FM",
        "Diffusion",
        "LMM V",
        "LMM E",
        "Boot V",
        "Boot E",
        "MSE V",
        "MSE E",
        "CE V",
        "CE E",
        "Discrete FM",
        "AR",
        "Uniform CFG",
        "Log CFG",
    ]
    methods = (
        ["distilled_1step", "reflow_1step", "dfm", "diffusion"]
        + [
            f"flow_map_{obj}_{head}"
            for obj in ("lmm", "bootstrap", "consistency", "endpoint")
            for head in ("velocity", "endpoint")
        ]
        + ["dfm", "ar", "dirichlet_ode", "dirichlet_ode_log_grid"]
    )
    lines = [
        r"\begin{tabular}{lr*{8}{r}}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{Summaries only} & \multicolumn{4}{c}{All available information} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        r"Model & NFE & Dev & Hk & Dev0 & Hk0 & Dev & Hk & Dev0 & Hk0 \\",
        r"\midrule",
    ]
    for label, m, n in zip(labels, methods, [1] * 12 + [4, 249, 40, 40], strict=True):
        if n == 4:
            lines.append(r"\midrule")
        vals = [
            summary.loc[(m, n, s), k + suffix] for suffix in ("_floor", "") for s in ("v1", "v0") for k in ("dev", "hk")
        ]
        lines.append(" & ".join([label, str(n)] + [f"${x:.5f}$" for x in vals]) + r" \\")
    (GEN / "bounds_full.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]))


if __name__ == "__main__":
    bounds()
