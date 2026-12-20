"""NFE-vs-quality frontier driver — the Phase 3/4 headline figure (plan section 6).

Samples a trained generator at a range of NFE budgets and scores each setting on
the SAME metrics, then assembles the Pareto curve of NFE vs quality. This is the
single image that answers the second half of the central question.

Points on the curve:
  - many-step ODE (e.g. 100, 50, 20, 10, 5, 2 steps)  -> the flow's own frontier
  - 1-step distilled student (``train_accel``)         -> the acceleration payoff
  - flow-map student(s) at 1/2/4 jumps (``train_flowmap``)

(AR / masked-diffusion / DFM baselines are not sampled here yet.)

NFE CONVENTION (the x-axis).  ``nfe`` is the number of network forward passes per
generated sequence, i.e. COMPUTE cost: classifier-free guidance evaluates the
network twice per step (conditional + unconditional), so a guided step counts 2.
The same rule is applied to every method (``effective_nfe``). ``cfg_weight == 1``
is exactly the conditional model, so it is sampled unguided and costs 1 per step.
``steps`` records the number of integration steps / flow-map jumps. A student that
was distilled from a guided teacher has the guidance baked in: it is sampled
unguided (1 pass per jump) and the baked weight is recorded as ``baked_cfg_weight``.

Quality per point: FBD (lower better) + on-target MAE (lower better) against a
held-out oracle (``--oracle_variant 1``, never the oracle used for training any
guidance), plus k-mer JS and GC content. Every point is the mean over ``--seeds``
independent sampling seeds; the JSON carries the std and the raw per-seed runs.
ALL metrics are computed on hard (argmax) sequences for every method — an ODE's
soft simplex state is never fed to the oracle.

Usage (real run, after Phases 1-4 training):
    python -m enhancer_flow.eval.frontier \
        --ckpt runs/<ts>/phase2_cond_cfg/checkpoints \
        --distilled runs/<ts>/phase3_accel_distill/checkpoints \
        --flow_map runs/<ts>/phase4_flowmap_endpoint/checkpoints \
        --oracle_dir runs/oracle_v1 --out runs/frontier.json --plot runs/frontier.png

Smoke (random models, verifies the driver + JSON output):
    python -m enhancer_flow.eval.frontier --smoke
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from ..data.encoding import ALPHABET
from ..flows.guidance import make_cfg_velocity, make_plain_velocity
from ..flows.sampler import generate
from .metrics import fbd, jensen_shannon, kmer_spectrum, nfe_quality_frontier

# Per-method fold_in ids so the random stream of one (method, steps, seed) point
# never depends on which other points were requested.
_METHOD_ID = {"ode": 0, "distilled": 1, "flow_map": 2}

NFE_CONVENTION = ("network forward passes per sequence; classifier-free guidance "
                  "counts 2 per step (conditional + unconditional)")


# --------------------------------------------------------------------------
# NFE accounting (single source of truth for every method)
# --------------------------------------------------------------------------
def normalize_cfg(cfg_weight: float | None) -> float | None:
    """``None`` for "no runtime guidance". w == 1 IS the conditional model, so it is
    sampled unguided instead of paying for a redundant unconditional pass."""
    if cfg_weight is None or float(cfg_weight) == 1.0:
        return None
    return float(cfg_weight)


def effective_nfe(steps: int, cfg_weight: float | None = None) -> int:
    """Network forward passes per sequence for ``steps`` ODE steps / flow-map jumps."""
    return int(steps) * (2 if normalize_cfg(cfg_weight) is not None else 1)


# --------------------------------------------------------------------------
# sampling (jitted so wall-clock timing excludes tracing/compilation)
# --------------------------------------------------------------------------
@nnx.jit(static_argnames=("seq_len", "num_steps", "cfg_weight", "guidance_space"))
def _ode_ids(model, key, cond, *, seq_len, num_steps, cfg_weight, guidance_space):
    if cfg_weight is None:
        v_fn = make_plain_velocity(model)
    else:
        v_fn = make_cfg_velocity(model, weight=cfg_weight, guidance_space=guidance_space)
    x = generate(v_fn, key, cond, seq_len, num_steps=num_steps)
    return x.argmax(-1).astype(jnp.int32)  # hard ids, same as every other method


@nnx.jit(static_argnames=("seq_len",))
def _one_step_ids(student, key, cond, *, seq_len):
    from ..accel.distillation import one_step_generate
    return one_step_generate(student, key, cond, seq_len)


@nnx.jit(static_argnames=("seq_len", "num_steps", "cfg_weight"))
def _flow_map_ids(model, key, cond, *, seq_len, num_steps, cfg_weight):
    from ..accel.flow_map import flow_map_generate
    return flow_map_generate(model, key, cond, seq_len, num_steps=num_steps, cfg_weight=cfg_weight)


def _timed(fn, tag, warmed: set) -> tuple[np.ndarray, float]:
    """Run ``fn()`` and return ``(ids, seconds)``. The first call per ``tag`` is an
    untimed warm-up (compile); the timed call blocks until the device is done —
    JAX dispatch is async, so without the block we would time only the launch."""
    if tag not in warmed:
        jax.block_until_ready(fn())
        warmed.add(tag)
    t0 = time.perf_counter()
    out = jax.block_until_ready(fn())
    return np.asarray(out), time.perf_counter() - t0


def _ids_to_seqs(ids: np.ndarray) -> list[str]:
    return ["".join(ALPHABET[int(j)] for j in row) for row in ids]


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
@dataclass
class RealReference:
    """Held-out real data, with everything that doesn't depend on the generator
    computed once (the k-mer spectra of ~40k sequences are slow to recompute)."""
    seqs: list[str]
    emb: np.ndarray                      # oracle embeddings of the real sequences
    kmer_spectra: dict[int, np.ndarray]

    @classmethod
    def build(cls, seqs: list[str], emb: np.ndarray, ks=(3, 4)) -> "RealReference":
        return cls(seqs, emb, {k: kmer_spectrum(seqs, k) for k in ks})


@nnx.jit
def _oracle_apply(oracle, onehot):
    return oracle(onehot, train=False, return_embedding=True)  # (pred, embedding)


def oracle_outputs(oracle, ids: np.ndarray, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Oracle predictions and penultimate embeddings of hard sequences ``(N, L)``."""
    preds, embs = [], []
    for i in range(0, len(ids), batch_size):
        oh = jax.nn.one_hot(jnp.asarray(ids[i:i + batch_size]), 4)
        p, e = _oracle_apply(oracle, oh)
        preds.append(np.asarray(p))
        embs.append(np.asarray(e))
    return np.concatenate(preds), np.concatenate(embs)


def evaluate_sample_set(
    ids: np.ndarray, oracle, ref: RealReference, target: np.ndarray,
    stats: dict | None = None, pwms=None,
) -> dict:
    """Score one set of generated hard sequences ``ids (N, L)``: FBD, on-target MAE,
    k-mer JS, GC and (if ``pwms`` is supplied) TF-motif enrichment vs. the real set.

    ``target`` is ``(C,)`` or ``(N, C)`` in the units the oracle predicts (the
    standardized units the generator is conditioned in). If ``stats`` (mean/std) is
    given the prediction is de-standardized first, so ``target`` must then be raw.
    """
    ids = np.asarray(ids)
    seqs = _ids_to_seqs(ids)
    pred, gen_emb = oracle_outputs(oracle, ids)
    if stats is not None:
        pred = pred * np.array(stats["std"]) + np.array(stats["mean"])
    metrics = {
        "fbd": fbd(gen_emb, ref.emb),
        "on_target_mae": float(np.abs(pred - target).mean()),
        "kmer_js": {k: jensen_shannon(kmer_spectrum(seqs, k), spec)
                    for k, spec in ref.kmer_spectra.items()},
        "gc_mean": float(np.mean([(s.count("G") + s.count("C")) / len(s) for s in seqs])),
    }
    if pwms:
        from .motifs import motif_enrichment
        enr = motif_enrichment(seqs, ref.seqs, pwms)
        # summarize: mean |log2_ratio| over motifs (0 = recovers all TF programs)
        metrics["motif_mean_abs_log2ratio"] = float(
            np.mean([abs(d["log2_ratio"]) for d in enr.values()])
        )
        metrics["motif_enrichment"] = enr
    return metrics


# --------------------------------------------------------------------------
# the frontier
# --------------------------------------------------------------------------
def _point_key(key, seed: int, method: str, steps: int):
    k = jax.random.fold_in(key, seed)
    k = jax.random.fold_in(k, _METHOD_ID[method])
    return jax.random.fold_in(k, steps)


def run_frontier(
    model, oracle, key, cond, seq_len, ref: RealReference, target, stats=None, *,
    nfe_list=(), cfg_weight=None, guidance_space: str = "velocity",
    distilled=None, distilled_baked_cfg: float | None = None,
    flow_map=None, flow_map_nfe=(1, 2, 4), flow_map_cfg_weight=None,
    flow_map_baked_cfg: float | None = None, flow_map_label="flow_map",
    seeds=(0,), pwms=None, verbose: bool = True,
) -> list[dict]:
    """Sample + score every requested point for every seed. Returns the RAW per-seed
    rows; feed them to ``aggregate_rows`` for mean/std.

    ``nfe_list`` holds ODE STEP counts (the row's ``nfe`` is the effective compute,
    see ``effective_nfe``). ``flow_map_nfe`` holds flow-map JUMP counts.
    """
    rows: list[dict] = []
    warmed: set = set()
    cfg_w = normalize_cfg(cfg_weight)
    fm_w = normalize_cfg(flow_map_cfg_weight)

    def log(msg):
        if verbose:
            print(msg)

    for seed in seeds:
        for steps in nfe_list:
            sk = _point_key(key, seed, "ode", steps)
            ids, wall = _timed(
                lambda: _ode_ids(model, sk, cond, seq_len=seq_len, num_steps=steps,
                                 cfg_weight=cfg_w, guidance_space=guidance_space),
                ("ode", steps), warmed)
            m = evaluate_sample_set(ids, oracle, ref, target, stats, pwms)
            m.update({"method": "dirichlet_ode", "steps": steps, "nfe": effective_nfe(steps, cfg_w),
                      "guided": cfg_w is not None, "cfg_weight": cfg_w, "seed": seed,
                      "wall_s": round(wall, 4)})
            rows.append(m)
            log(f"  [seed {seed}] ODE steps={steps:>4} (NFE={m['nfe']:>4}): "
                f"FBD={m['fbd']:.3f}  MAE={m['on_target_mae']:.3f}")

        if distilled is not None:
            sk = _point_key(key, seed, "distilled", 1)
            ids, wall = _timed(lambda: _one_step_ids(distilled, sk, cond, seq_len=seq_len),
                               ("distilled", 1), warmed)
            m = evaluate_sample_set(ids, oracle, ref, target, stats, pwms)
            m.update({"method": "distilled_1step", "steps": 1, "nfe": 1, "guided": False,
                      "cfg_weight": None, "baked_cfg_weight": distilled_baked_cfg,
                      "seed": seed, "wall_s": round(wall, 4)})
            rows.append(m)
            log(f"  [seed {seed}] 1-step distilled: FBD={m['fbd']:.3f}  MAE={m['on_target_mae']:.3f}")

        if flow_map is not None:
            for jumps in flow_map_nfe:
                sk = _point_key(key, seed, "flow_map", jumps)
                ids, wall = _timed(
                    lambda: _flow_map_ids(flow_map, sk, cond, seq_len=seq_len, num_steps=jumps,
                                          cfg_weight=fm_w),
                    ("flow_map", flow_map_label, jumps), warmed)
                m = evaluate_sample_set(ids, oracle, ref, target, stats, pwms)
                m.update({"method": flow_map_label, "steps": jumps, "jumps": jumps,
                          "nfe": effective_nfe(jumps, fm_w), "guided": fm_w is not None,
                          "cfg_weight": fm_w, "baked_cfg_weight": flow_map_baked_cfg,
                          "seed": seed, "wall_s": round(wall, 4)})
                rows.append(m)
                log(f"  [seed {seed}] {flow_map_label} jumps={jumps} (NFE={m['nfe']:>2}): "
                    f"FBD={m['fbd']:.3f}  MAE={m['on_target_mae']:.3f}")
    return rows


_SCALARS = ("fbd", "on_target_mae", "gc_mean", "wall_s", "motif_mean_abs_log2ratio")
_STATIC = ("method", "nfe", "steps", "jumps", "guided", "cfg_weight", "baked_cfg_weight")


def aggregate_rows(rows: list[dict]) -> list[dict]:
    """Collapse per-seed rows into one point per (method, nfe, steps): mean of every
    scalar metric as ``<name>`` and its sample std (ddof=1; 0 for one seed) as
    ``<name>_std``, plus ``n_seeds``. First-seen order is preserved."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["method"], r["nfe"], r.get("steps", r["nfe"])), []).append(r)
    out = []
    for rs in groups.values():
        agg = {k: rs[0][k] for k in _STATIC if k in rs[0]}
        agg["n_seeds"] = len(rs)
        for k in _SCALARS:
            vals = [r[k] for r in rs if k in r]
            if vals:
                agg[k] = float(np.mean(vals))
                agg[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        if "kmer_js" in rs[0]:
            agg["kmer_js"] = {k: float(np.mean([r["kmer_js"][k] for r in rs])) for k in rs[0]["kmer_js"]}
        out.append(agg)
    return out


def build_result(rows: list[dict], meta: dict | None = None) -> dict:
    """The JSON document ``plot_frontier`` consumes."""
    points = aggregate_rows(rows)
    front = nfe_quality_frontier([(p["nfe"], -p["fbd"]) for p in points])
    return {"meta": {"nfe_convention": NFE_CONVENTION, **(meta or {})},
            "points": points, "runs": rows, "pareto_minus_fbd": front}


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")


def write_result(result: dict, out: str | Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=_json_default))
    return out


def print_table(points: list[dict]) -> None:
    print(f"\n{'method':<22}{'NFE':>5}{'steps':>6}  {'FBD':>16}  {'MAE':>16}  {'wall_s':>8}")
    for p in sorted(points, key=lambda p: (p["method"], p["nfe"])):
        print(f"{p['method']:<22}{p['nfe']:>5}{p.get('steps', p['nfe']):>6}  "
              f"{p['fbd']:>8.3f} ± {p['fbd_std']:<5.3f}  "
              f"{p['on_target_mae']:>8.3f} ± {p['on_target_mae_std']:<5.3f}  {p['wall_s']:>8.3f}")


# --------------------------------------------------------------------------
# checkpoint loading (same layout train.py / train_accel.py / train_flowmap.py write)
# --------------------------------------------------------------------------
_ARCH_FIELDS = ("seq_len", "d_model", "n_blocks", "n_heads", "conv_layers", "cond_dim",
                "conditional", "guidance_space", "fm_parametrization", "fm_cfg_weight", "mode")


def read_run_config(ckpt_dir):
    """A ``Config`` carrying the architecture/sampling fields saved next to a run's
    checkpoints (``<ckpt_dir>/config.yaml``)."""
    from etils import epath
    from omegaconf import OmegaConf
    from ..config import Config

    cfg = Config()
    path = epath.Path(ckpt_dir).resolve() / "config.yaml"
    if not path.exists():
        print(f"[frontier] WARNING: no config.yaml in {path.parent}; using default architecture")
        return cfg
    saved = OmegaConf.create(path.read_text())
    for f in _ARCH_FIELDS:
        if f in saved:
            setattr(cfg, f, saved[f])
    return cfg


def load_params(model: nnx.Module, ckpt_dir, *, item: str = "ema_state") -> nnx.Module:
    """Restore the latest checkpoint's ``item`` into ``model`` (in place)."""
    from etils import epath
    from orbax.checkpoint import v1 as ocp

    ckpt_dir = epath.Path(ckpt_dir).resolve()
    abstract = nnx.state(model, nnx.Param)  # generator checkpoints are Param-only
    with ocp.training.Checkpointer(ckpt_dir) as ckptr:
        restored = ckptr.load_checkpointables(abstract_checkpointables={item: abstract})
    nnx.update(model, restored[item])
    return model


def load_oracle(oracle_dir, seq_len: int, variant: int):
    """Oracle checkpoints (``oracle.train``) store the FULL state (incl. BatchNorm
    running stats) under ``state``."""
    from etils import epath
    from orbax.checkpoint import v1 as ocp
    from ..oracle import build_oracle

    oracle = build_oracle(seq_len, variant=variant)
    with ocp.training.Checkpointer(epath.Path(oracle_dir).resolve()) as ckptr:
        restored = ckptr.load_checkpointables(abstract_checkpointables={"state": nnx.state(oracle)})
    nnx.update(oracle, restored["state"])
    return oracle


def _cond_spec(cfg):
    from ..data import ConditionSpec
    return ConditionSpec("vector", dim=cfg.cond_dim)


def load_denoiser(ckpt_dir):
    from ..models import build_model
    cfg = read_run_config(ckpt_dir)
    model = build_model(cfg, _cond_spec(cfg), nnx.Rngs(0))
    return load_params(model, ckpt_dir), cfg


def load_flow_map(ckpt_dir):
    from ..train_flowmap import build_flow_map
    cfg = read_run_config(ckpt_dir)
    model = build_flow_map(cfg, _cond_spec(cfg), 0)
    return load_params(model, ckpt_dir), cfg


# --------------------------------------------------------------------------
# smoke
# --------------------------------------------------------------------------
def run_smoke(out: str | Path = "frontier_smoke.json") -> dict:
    from ..models import DenoiserDiT
    from ..models.flow_map import FlowMapDiT
    from ..oracle import build_oracle

    seq_len, n = 32, 24
    model = DenoiserDiT(seq_len=seq_len, d_model=32, n_blocks=2, n_heads=4, rngs=nnx.Rngs(0))
    distilled = DenoiserDiT(seq_len=seq_len, d_model=32, n_blocks=2, n_heads=4, rngs=nnx.Rngs(1))
    # endpoint parametrization (the Roos-2026 default) + guided generation
    fmap = FlowMapDiT(seq_len=seq_len, d_model=32, n_blocks=2, n_heads=4,
                      parametrization="endpoint", rngs=nnx.Rngs(2))
    oracle = build_oracle(seq_len, variant=1, seed=3)  # held-out for scoring
    key = jax.random.key(0)
    cond = jnp.zeros((n, 2))
    target = np.array([0.0, 0.0], np.float32)
    # fake "real" reference set
    real_ids = np.asarray(jax.random.randint(jax.random.key(9), (n, seq_len), 0, 4))
    _, real_emb = oracle_outputs(oracle, real_ids)
    ref = RealReference.build(_ids_to_seqs(real_ids), real_emb)

    rows = run_frontier(model, oracle, key, cond, seq_len, ref, target, None,
                        nfe_list=[8, 4, 2], cfg_weight=2.0,
                        distilled=distilled, flow_map=fmap,
                        flow_map_nfe=(1, 2), flow_map_cfg_weight=2.0,
                        flow_map_label="flow_map_endpoint", seeds=(0, 1))
    result = build_result(rows, {"smoke": True, "n": n, "seeds": [0, 1]})
    points = result["points"]
    write_result(result, out)

    assert len(rows) == 12 and len(points) == 6, (len(rows), len(points))
    assert all(np.isfinite(r["fbd"]) and r["wall_s"] > 0 for r in rows)
    assert all(p["n_seeds"] == 2 and "fbd_std" in p for p in points)
    methods = {p["method"] for p in points}
    assert methods == {"dirichlet_ode", "distilled_1step", "flow_map_endpoint"}
    # one NFE convention for every method: guided steps/jumps cost 2 passes
    assert all(p["guided"] and p["nfe"] == 2 * p["steps"]
               for p in points if p["method"] != "distilled_1step")
    # different seeds must give different samples
    ode8 = [r["fbd"] for r in rows if r["method"] == "dirichlet_ode" and r["steps"] == 8]
    assert len(set(ode8)) == 2, "seeds produced identical samples"
    print(f"[smoke] PASS — {len(rows)} runs -> {len(points)} points across "
          f"{len(methods)} methods + Pareto, written to {out}")
    return result


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _csv(s: str, typ=int) -> list:
    return [typ(x) for x in s.split(",") if x.strip()]


def run_real(a) -> dict:
    from ..data.deepstarr import load_deepstarr

    model, cfg = load_denoiser(a.ckpt)
    seq_len = cfg.seq_len
    if not cfg.conditional:
        print("[frontier] WARNING: --ckpt is an unconditional model; CFG / on-target MAE are meaningless")
    oracle = load_oracle(a.oracle_dir, seq_len, a.oracle_variant)

    # held-out real reference: the TEST split, embedded by the scoring oracle
    test = load_deepstarr(a.data_dir, download=a.download)["test"]
    rng = np.random.default_rng(0)
    rows_idx = np.arange(len(test))
    if a.n_real and a.n_real < len(test):
        rows_idx = np.sort(rng.choice(len(test), a.n_real, replace=False))
    real_ids = test.indices[rows_idx].astype(np.int32)
    _, real_emb = oracle_outputs(oracle, real_ids)
    ref = RealReference.build(_ids_to_seqs(real_ids), real_emb)
    print(f"[frontier] real reference: {len(real_ids)} test sequences, oracle v{a.oracle_variant}")

    if a.cond_mode == "target":      # every sample asks for the same (dev, hk)
        target = np.array([a.target_dev, a.target_hk], np.float32)
        cond = np.tile(target, (a.n, 1))
    else:                            # every sample asks for a real test condition
        sel = np.sort(rng.choice(len(test), a.n, replace=False))
        cond = target = test.conditions[sel].astype(np.float32)
    cond = jnp.asarray(cond)
    key = jax.random.key(a.seed)
    seeds = _csv(a.seeds)
    common = dict(seeds=seeds, verbose=True)

    cfg_w = normalize_cfg(a.cfg_weight)
    distilled = d_cfg = None
    if a.distilled:
        distilled, dcfg = load_denoiser(a.distilled)
        d_cfg = dcfg.fm_cfg_weight or None
    rows = run_frontier(model, oracle, key, cond, seq_len, ref, target, None,
                        nfe_list=_csv(a.nfe), cfg_weight=cfg_w, guidance_space=cfg.guidance_space,
                        distilled=distilled, distilled_baked_cfg=d_cfg, **common)

    for path in a.flow_map or []:
        fmap, fcfg = load_flow_map(path)
        baked = fcfg.fm_cfg_weight or None
        label = f"flow_map_{fcfg.mode}_{fcfg.fm_parametrization}" if fcfg.mode else "flow_map"
        rows += run_frontier(model, oracle, key, cond, seq_len, ref, target, None, nfe_list=[],
                             flow_map=fmap, flow_map_nfe=_csv(a.flow_map_nfe),
                             flow_map_cfg_weight=a.flow_map_cfg_weight, flow_map_baked_cfg=baked,
                             flow_map_label=label, **common)
        if baked and normalize_cfg(baked) != cfg_w:
            print(f"[frontier] WARNING: {label} distilled a teacher guided at w={baked} but the ODE "
                  f"baseline is sampled at w={cfg_w or 1.0}; pass --cfg_weight {baked} for a like-for-like curve")

    meta = {"n": a.n, "seeds": seeds, "cond_mode": a.cond_mode, "target": np.asarray(target).tolist()
            if a.cond_mode == "target" else None, "cfg_weight": cfg_w, "ckpt": str(a.ckpt),
            "distilled": a.distilled, "flow_map": a.flow_map, "oracle_dir": str(a.oracle_dir),
            "oracle_variant": a.oracle_variant, "n_real": int(len(real_ids)),
            "units": "standardized (dev, hk)"}
    return build_result(rows, meta)


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample at several NFE budgets and score the frontier.")
    ap.add_argument("--ckpt", help="teacher/flow run's <run>/checkpoints (ema_state + config.yaml)")
    ap.add_argument("--distilled", default=None, help="1-step student's checkpoints dir (train_accel)")
    ap.add_argument("--flow_map", nargs="+", default=None, help="flow-map student checkpoints dir(s)")
    ap.add_argument("--oracle_dir", default="runs/oracle_v1", help="held-out scoring oracle checkpoint dir")
    ap.add_argument("--oracle_variant", type=int, default=1)
    ap.add_argument("--data_dir", default="./data_cache")
    ap.add_argument("--download", action="store_true", help="download DeepSTARR if missing")
    ap.add_argument("--out", default=None, help="JSON path (default runs/frontier.json; smoke: frontier_smoke.json)")
    ap.add_argument("--plot", default=None, help="also render the figure to this PNG path")
    ap.add_argument("--nfe", default="100,50,20,10,5,2", help="ODE step counts")
    ap.add_argument("--flow_map_nfe", default="1,2,4", help="flow-map jump counts")
    ap.add_argument("--cfg_weight", type=float, default=1.0,
                    help="runtime CFG weight for the ODE (1 = plain conditional). Set it to the "
                         "students' fm_cfg_weight for a like-for-like comparison")
    ap.add_argument("--flow_map_cfg_weight", type=float, default=None,
                    help="runtime CFG for the flow map; leave unset for students distilled from a "
                         "guided teacher (guidance is already baked in)")
    ap.add_argument("--n", type=int, default=512, help="sequences per point")
    ap.add_argument("--n_real", type=int, default=0, help="subsample the real test set (0 = all)")
    ap.add_argument("--seeds", default="0,1,2", help="sampling seeds; each point is their mean ± std")
    ap.add_argument("--seed", type=int, default=0, help="base PRNG seed")
    ap.add_argument("--cond_mode", choices=("target", "real"), default="target",
                    help="target: all samples request (target_dev, target_hk); real: each requests "
                         "a real test condition (FBD vs the full real set is then like-for-like)")
    ap.add_argument("--target_dev", type=float, default=1.5, help="standardized units")
    ap.add_argument("--target_hk", type=float, default=-1.0, help="standardized units")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    out = a.out or ("frontier_smoke.json" if a.smoke else "runs/frontier.json")
    if a.smoke:
        result = run_smoke(out)
    else:
        if not a.ckpt:
            ap.error("--ckpt is required (or use --smoke)")
        result = run_real(a)
        write_result(result, out)
        print(f"[frontier] wrote {out}")
    print_table(result["points"])

    if a.plot:
        from .plot_frontier import plot_frontier
        print(f"[frontier] plotted {plot_frontier(result, a.plot)}")


if __name__ == "__main__":
    main()
