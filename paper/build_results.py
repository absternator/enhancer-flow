"""Build held-out tables and plots from raw draws. Run from the repository root."""

import argparse
from pathlib import Path
import json
import shutil

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

seeds = argparse.ArgumentParser()
seeds.add_argument("--seeds", type=int, nargs="+", default=[69,70,71])
seeds = seeds.parse_args().seeds
if seeds not in ([69], [69, 70, 71]):
    raise SystemExit("Use seed 69 alone or the complete independent cohort 69 70 71.")
pilot = len(seeds) == 1
home = Path(__file__).resolve().parent
base = home / "pilot" if pilot else home
figs, gen = base / "figures", base / "generated"
for path in (figs, gen):
    path.mkdir(exist_ok=True, parents=True)
D, R, A, F, M, U, P, L = (
    "distilled_1step",
    "reflow_1step",
    "ar",
    "dfm",
    "diffusion",
    "dirichlet_ode",
    "dirichlet_ode_plain",
    "dirichlet_ode_log_grid",
)
names = dict(
    zip(
        (D, R, A, F, M, U, P, L),
        ("Distillation", "Reflow", "AR", "Discrete FM", "Diffusion", "Uniform CFG", "Plain ODE", "Log CFG"),
    )
)
for loss, label in zip(("lmm", "bootstrap", "consistency", "endpoint"), ("LMM", "Boot", "MSE", "CE")):
    for head in ("velocity", "endpoint"):
        names[f"flow_map_{loss}_{head}"] = label + " " + head[0].upper()
V = "flow_map_lmm_velocity"


def load():
    frames = []
    signature = None
    for seed in seeds:
        root = Path(f"runs/{'paper' if seed == 69 else 'independent'}_seed{seed}_w2")
        doc = json.loads((root / "frontier_real.json").read_text())
        m = doc["meta"]
        assert m["cond_mode"] == "real" and m["n"] == 512
        if seed == 69:
            assert m["device"] == "NVIDIA L40S"
        print(seed, m["device"])
        assert len(set(m["condition_indices"])) == 512 and m["n_real"] == 41186
        assert m["condition_indices"] == np.sort(np.random.default_rng(0).choice(41186, 512, replace=False)).tolist()
        assert m["split"] == "test" and m["seeds"] == [0, 1, 2] and m["field"] == "analytic"
        ck = m["checkpoints"]
        assert len(ck) == 14 and {v["train_seed"] for v in ck.values()} == {seed}
        assert all(v.get("teacher_weight", 2) == 2 and v.get("teacher_steps", 100) == 100 for v in ck.values())
        sig = [m[k] for k in ("condition_indices", "seed", "ode_weights", "oracle_dir", "second_oracle_dir", "n_real")]
        if frames:
            assert sig == signature
        signature = sig
        x = pd.json_normalize(doc["runs"]).set_index(["method", "nfe", "seed"]).sort_index()
        assert len(x) == 141 and x.index.is_unique and set(x.index.get_level_values(0)) == set(names)
        counts = x.groupby(level=["method", "nfe"]).size()
        assert len(counts) == 47 and (counts == 3).all() and set(x.index.get_level_values("seed")) == {0, 1, 2}
        for prefix in ("", "secondary_"):
            scores = x.filter(regex=f"^{prefix}(dev_mae|hk_mae|on_target_mae|shuffled_mae|pairing_gain)$")
            assert np.isfinite(scores).all().all()
            paired = x[prefix + "on_target_mae"]
            np.testing.assert_allclose(paired, (x[prefix + "dev_mae"] + x[prefix + "hk_mae"]) / 2, atol=2e-6)
            np.testing.assert_allclose(x[prefix + "pairing_gain"], x[prefix + "shuffled_mae"] - paired, atol=1e-10)
        summary = pd.DataFrame(doc["points"]).set_index(["method", "nfe"]).sort_index()
        for k in ["on_target_mae", "shuffled_mae", "pairing_gain", "secondary_on_target_mae", "fbd", "wall_s"]:
            by_setting = x[k].groupby(level=["method", "nfe"])
            np.testing.assert_allclose(by_setting.mean(), summary[k], atol=1e-10)
            np.testing.assert_allclose(by_setting.std(), summary[k + "_std"], atol=1e-10)
        if frames:
            assert frames[0].index.equals(x.index)
        assert ((x.unique_fraction == 1).all() and (x.train_exact_fraction == 0).all()), (
            "Update diversity claims"
        )
        frames.append(x)
    group = ["method", "nfe"]
    if pilot:
        units = frames[0]
    else:
        units = pd.concat([x.groupby(level=group).mean(numeric_only=True) for x in frames], keys=seeds)
    mean = units.groupby(level=group).mean(numeric_only=True)
    sd = units.groupby(level=group).std(numeric_only=True)
    timing=frames[0].groupby(level=group)["wall_s"]
    mean["wall_s"],sd["wall_s"]=timing.mean(),timing.std()
    mean.join(sd.add_suffix("_sd")).to_csv(gen / "real.csv")
    return mean, sd


def frontier(frame, error):
    """Minimize NFE, FBD and error jointly. Retain ties in all three coordinates."""
    costs = frame.reset_index()[["nfe", "fbd", error]].to_numpy()
    assert np.isfinite(costs).all()
    return [not ((costs <= point).all(1) & (costs < point).any(1)).any() for point in costs]


real, sd = load()
tradeoffs = real[["fbd", "on_target_mae", "secondary_on_target_mae"]].copy()
tradeoffs["front_v1"] = frontier(real, "on_target_mae")
tradeoffs["front_v0"] = frontier(real, "secondary_on_target_mae")
tradeoffs.to_csv(gen / "frontier.csv")
if pilot:
    expected = {(D, 1), (R, 1), (V, 1), (A, 249)} | {(F, n) for n in (2, 4, 20, 100)}
    for column in ("front_v1", "front_v0"):
        assert set(tradeoffs.index[tradeoffs[column]]) == expected, "Update the frontier analysis"
    shutil.copyfile("runs/paper_seed69_w2/frontier_real.png", figs / "frontier_real.png")
requests = json.loads(Path("analysis/seed69/requests.json").read_text())
groups = [
    [(D, 1), (R, 1), (V, 1), (F, 1), (M, 1)],
    [(F, 2), (F, 4), (F, 20), (F, 100), (M, 100), (A, 249), (U, 200), (U, 40), (L, 40)],
]


def table(path, header, rows):
    lines = [
        r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(row) + r" \\" if row else r"\midrule")
    (gen / (path + ".tex")).write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")


if pilot:
    bounds = pd.read_csv("research/bounds_seed69.csv")
    keys = ["method", "nfe", "draw", "scorer"]
    assert len(bounds) == 282 and not bounds.duplicated(keys).any()
    means = bounds.groupby(["method", "nfe", "scorer"]).mean(numeric_only=True)
    metrics = ["dev_floor", "hk_floor"]
    for scorer, field in [("v1", "pairing_gain"), ("v0", "secondary_pairing_gain")]:
        scores = means.xs(scorer, level="scorer")
        np.testing.assert_allclose(scores.joint_gain, real[field])
        one = scores.xs(1, level="nfe")
        assert len(one) == 12
        for suffix in ("floor", "jensen"):
            positive = one[["dev_" + suffix, "hk_" + suffix]].min(axis=1) > 0
            assert set(one.index[positive]) == {D}
    rows = []
    for idx in [(m, 1) for m in names if (m, 1) in real.index] + [(F, 4), (A, 249), (U, 40), (L, 40)]:
        if idx == (F, 4):
            rows.append([])
        row = [names[idx[0]], str(idx[1])]
        for scorer in ("v1", "v0"):
            row.extend(f"${v:.5f}$" for v in means.loc[(*idx, scorer), metrics])
        rows.append(row)
    table("bounds", ["Model", "NFE", "Dev (v1)", "Hk (v1)", "Dev (v0)", "Hk (v0)"], rows)


def coordinate_floor(c, m, e):
    c = np.sort(c)
    jensen = np.abs(c-m).mean()-e
    if jensen <= 0:
        return jensen
    def threshold(x, budget):
        return ((len(x)*max(0,budget)+x.cumsum())/np.arange(1,len(x)+1)).min()
    l = threshold(c,(e+m-c.mean())/2)
    u = -threshold(-c[::-1],(e-m+c.mean())/2)
    return np.abs(np.clip(c,l,u)[:,None]-c).mean()-e


def audit():
    rows, checks = [], []
    for mode in ["real","repeat","unseen","val","target"]:
        ref = None
        for seed in seeds:
            path = Path(f"runs/independent_seed{seed}_w2/frontier_{mode}.json")
            if mode=="target" and seed==69:
                path=Path("runs/paper_seed69_w2/frontier_target.json")
            doc=json.loads(path.read_text())
            meta=doc["meta"]
            assert {c["train_seed"] for c in meta["checkpoints"].values()}=={seed}
            assert meta["split"]==("val" if mode=="val" else "test")
            assert meta.get("unseen_pairs",False)==(mode=="unseen")
            if ref is not None:
                assert meta["condition_indices"]==ref["condition_indices"]
            ref=meta
            for p in doc["points"]:
                checks.append(dict(mode=mode,training_seed=seed,**{k:p[k] for k in ("method","nfe","on_target_mae","fbd","secondary_on_target_mae")},gain=p.get("pairing_gain")))
            if mode!="real":
                continue
            c=np.asarray(meta["requests"])
            assert c.shape==(512,2)
            if seed==69:
                original=json.loads(Path("runs/paper_seed69_w2/frontier_real.json").read_text())
                assert original["meta"]["condition_indices"]==meta["condition_indices"]
                doc=original
            for r in doc["runs"]:
                for scorer,prefix in [("v1",""),("v0","secondary_")]:
                    row=dict(method=r["method"],nfe=r["nfe"],training_seed=seed,draw=r["seed"],scorer=scorer)
                    for i,k in enumerate(("dev","hk")):
                        row[k+"_floor"]=coordinate_floor(c[:,i],r[prefix+k+"_mean"],r[prefix+k+"_mae"])
                        if prefix+"predictions" in r:
                            pred=np.asarray(r[prefix+"predictions"])[:,i]
                            g=np.abs(pred[:,None]-c[:,i]).mean()-np.abs(pred-c[:,i]).mean()
                            assert g+1e-5>=row[k+"_floor"]
                            row[k+"_observed"]=g
                    rows.append(row)
    pd.DataFrame(checks).to_csv(gen/"sensitivity.csv",index=False)
    b=pd.DataFrame(rows)
    b.to_csv(gen/"coordinates.csv",index=False)
    return b.groupby(["method","nfe","scorer"]).mean(numeric_only=True)


if not pilot:
    means=audit()
    metrics=["dev_floor","hk_floor"]
    rows=[]
    for idx in [(m,1) for m in names if (m,1) in real.index]+[(F,4),(A,249),(U,40),(L,40)]:
        row=[names[idx[0]],str(idx[1])]
        for scorer in ("v1","v0"):
            row.extend(f"$ {v:.5f}$" for v in means.loc[(*idx,scorer),metrics])
        rows.append(row)
    table("bounds",["Model","NFE","Dev (v1)","Hk (v1)","Dev (v0)","Hk (v0)"],rows)

rows = []
fields = ["on_target_mae", "pairing_gain", "fbd", "wall_s"]
for group in groups:
    if rows:
        rows.append([])
    for idx in group:
        row = [names[idx[0]], str(idx[1])]
        for k in ["shuffled_mae", *fields]:
            v = real.loc[idx, k]
            fmt = ".3f" if k == "fbd" else ".4f"
            cell = f"{v:{fmt}}" + r"\,$\pm$\," + f"{sd.loc[idx, k]:{fmt}}"
            if k != "shuffled_mae" and v == (max if k == "pairing_gain" else min)(real.loc[q, k] for q in group):
                cell = r"\textbf{" + cell + "}"
            row.append(cell)
        rows.append(row)
table(
    "main",
    ["Model", "NFE", "Shuffle", r"MAE $\downarrow$", r"Gain $\uparrow$", r"FBD $\downarrow$", r"Seconds $\downarrow$"],
    rows,
)

for part, keys, heads in [
    (
        "scores",
        [
            "on_target_mae",
            "dev_mae",
            "hk_mae",
            "dev_mean",
            "hk_mean",
            "specificity",
            "secondary_on_target_mae",
            "secondary_dev_mae",
            "secondary_hk_mae",
        ],
        ["MAE", "Dev", "Hk", r"$\bar d$", r"$\bar h$", "Diff", "MAE0", "Dev0", "Hk0"],
    ),
    (
        "quality",
        [
            "fbd",
            "gc_mean",
            "kmer_js.3",
            "kmer_js.4",
            "wall_s",
            "secondary_dev_mean",
            "secondary_hk_mean",
            "secondary_specificity",
        ],
        ["FBD", "GC", "JS3", "JS4", "Sec", r"$\bar d_0$", r"$\bar h_0$", "Diff0"],
    ),
    (
        "gain",
        [
            "shuffled_mae",
            "on_target_mae",
            "pairing_gain",
            "secondary_shuffled_mae",
            "secondary_on_target_mae",
            "secondary_pairing_gain",
        ],
        ["Shuffle", "Paired", "Gain", "Shuffle0", "Paired0", "Gain0"],
    ),
]:
    rows = []
    for i in sorted(real.index, key=lambda i: (list(names).index(i[0]), i[1])):
        row = [names[i[0]], str(i[1])]
        for k in keys:
            row.append(format(real.loc[i, k], ".4f" if k.startswith("kmer") or part == "gain" else ".3f"))
        rows.append(row)
    table("real" + part, ["Model", "NFE"] + heads, rows)

tr = pd.read_csv("analysis/seed69/training.csv").set_index("model")
tr = tr.loc[[U, A, F, M, D, R, *[m for m in names if m.startswith("flow_map_")]]].reset_index()
table(
    "training",
    ["Model", "Updates", "Batch", "Hours", "ms/update", "Examples/s"],
    [
        [
            names[r.model] if r.model != U else "Teacher",
            str(r.steps),
            str(r.batch),
            f"{r.hours:.3f}",
            f"{r.ms_per_step:.1f}",
            f"{r.examples_per_s:.1f}",
        ]
        for r in tr.itertuples()
    ],
)

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
        "axes.labelcolor": "#26354c",
    }
)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(figs / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


focus = [(D, 1), (R, 1), (V, 1), (F, 1), (M, 1), (F, 4), (U, 200), (L, 40), (A, 249)]
fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.95), sharey=True, layout="constrained")
for ax, k, label in zip(axes, fields, ["Activity MAE  ↓", "Pairing gain  ↑", "FBD  ↓"]):
    ax.grid(axis="x", color="#e3e8ee")
    ax.axhspan(-0.5, 4.5, color="#eef5f5", zorder=-2)
    for j, i in enumerate(focus):
        ax.errorbar(
            real.loc[i, k],
            j,
            xerr=sd.loc[i, k],
            fmt="o" if j < 5 else "s",
            color="#087b76" if j < 5 else "#95441d",
            ms=5,
            capsize=2,
            lw=1.1,
        )
    ax.set_title(label, fontsize=10, weight="bold")
    ax.set_ylim(len(focus) - 0.5, -0.5)
    ax.set_yticks(range(len(focus)), [names[m] + f"  ({b})" for m, b in focus])
    ax.tick_params(length=0, pad=4)
axes[0].set_xticks([0.66, 0.70, 0.74, 0.78])
axes[0].axvline(requests["median_predictor_mae"], ls="--", color="#5a6572", lw=1)
save(fig, "primary")
rest = [i for i in real.index if i not in focus]
rest.sort(key=lambda i: (list(names).index(i[0]), i[1]))
fig, axes = plt.subplots(1, 3, figsize=(7.6, 8.45), sharey=True, layout="constrained")
for ax, (k, title) in zip(
    axes,
    [
        ("on_target_mae", "Pair MAE"),
        ("pairing_gain", "Gain"),
        ("fbd", "FBD (log)"),
    ],
):
    for j, i in enumerate(rest):
        if j % 2 == 0:
            ax.axhspan(j - 0.5, j + 0.5, color="#eef3f7", zorder=-1)
        ax.errorbar(real.loc[i, k], j, xerr=sd.loc[i, k], fmt="o", ms=4, lw=1, color="#087b76")
    ax.set_yticks(range(len(rest)), [names[m] + f"  ({b})" for m, b in rest])
    ax.set_title(title, fontsize=10, weight="bold")
    ax.set_ylim(len(rest) - 0.5, -0.5)
    ax.grid(axis="x", color="#dfe6ee")
    ax.tick_params(length=0)
axes[1].axvline(0, ls="--", lw=0.8, color="#5a6572")
axes[2].set_xscale("log")
save(fig, "remaining")
# Keep the high-error ODE settings visible without compressing the main clusters.
styles = {
    D: ("Distillation", "o", "#00766b"),
    R: ("Reflow", "v", "#8a489c"),
    "flow_map": ("Flow maps", "s", "#677889"),
    F: ("Discrete FM", "D", "#1469ac"),
    M: ("Diffusion", "^", "#c35a13"),
    A: ("AR", "P", "#9c2348"),
    P: ("Plain ODE", "X", "#67523c"),
    U: ("Uniform CFG", "o", "#ba4813"),
    L: ("Log CFG", "s", "#00766b"),
}
fig, panels = plt.subplots(
    2, 2, sharex=True, figsize=(8, 4.05), height_ratios=[1, 2.8],
    gridspec_kw=dict(left=.06, right=.99, bottom=.14, top=.77, hspace=.16, wspace=.18),
)
handles = []
for method, (label, marker, color) in styles.items():
    handles.append(plt.Line2D([], [], ls="", marker=marker, color=color, label=label,
                              mfc="white" if method in (U, L) else color, ms=5))
handles.append(plt.Line2D([], [], ls="", marker="o", mfc="none", mec="black",
                          ms=8, label="Joint frontier"))
fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False,
           columnspacing=1.6, handletextpad=.35, handlelength=1.2, fontsize=10)

# Spread the twelve one-pass settings by family on the logarithmic axis.
one_pass = {D: -.32, R: -.16, "flow_map": 0, F: .16, M: .32}

for (top, bottom), k, title, limits, ticks in zip(
    panels.T, ["fbd", "on_target_mae"],
    ["Feature distance (FBD)  ↓", "Paired activity error (MAE)  ↓"],
    [((22, 82), (.38, 3)), ((1.25, 1.96), (.53, .96))],
    [([30, 60], [.5, 1, 2]), ([1.4, 1.8], [.6, .7, .8, .9])],
):
    top.set_title(title, fontsize=11, weight="bold", pad=6)
    top.spines.bottom.set_visible(False)
    bottom.set_xlabel("Network evaluations (NFE)")
    for ax, bounds, values in zip((top, bottom), limits, ticks):
        ax.set(xscale="log", xlim=(.62, 315), ylim=bounds)
        if k == "fbd":
            ax.set_yscale("log")
        ax.set_yticks(values, [str(v) for v in values])
        budgets = [1, 2, 4, 10, 20, 40, 100, 249]
        ax.set_xticks(budgets, budgets)
        ax.minorticks_off()
        ax.tick_params(length=0, pad=4)
        ax.grid(color="#e1e6ec", lw=.65)
        ax.plot([0], [int(ax is bottom)], transform=ax.transAxes, clip_on=False,
                marker=[(-1, -.5), (1, .5)], ms=8, color="black")
    for idx in real.index:
        method, nfe = idx
        family = "flow_map" if method.startswith("flow_map_") else method
        x = np.exp(one_pass[family]) if nfe == 1 else nfe
        _, marker, color = styles[family]
        y, err = real.loc[idx, k], sd.loc[idx, k]
        ax = top if y >= top.get_ylim()[0] else bottom
        selected = tradeoffs.loc[idx, "front_v1"]
        ax.errorbar(x, y, yerr=err, fmt=marker, color=color, ms=4.6,
                    mfc="white" if method in (U, L) else color, lw=1, capsize=1.6,
                    zorder=5 if selected else 3)
        if selected:
            ax.plot(x, y, "o", ms=8.5, mfc="none", mec="black", mew=.9, zorder=4)

ink = "#394659"
steps = real.fbd.groupby(level="nfe").min().cummin()
panels[1, 0].step(steps.index, steps, where="post", ls="--", color=ink, lw=1.2)
panels[1, 0].plot([.72, 1.05], [.55, .55], ls="--", color=ink, lw=1.2)
panels[1, 0].text(1.12, .55, "Best FBD within budget", va="center", color=ink, fontsize=9)
for v, label in [(.55956, "Real · original requests"), (.91774, "Real · reassigned requests")]:
    ax = panels[1, 1]
    ax.axhline(v, color=ink, ls="--", lw=1)
    ax.annotate(label, (.72, v), xytext=(0, 3), textcoords="offset points", color=ink)
save(fig, "frontier_real")
print("Built", base, "with training seeds", seeds)
