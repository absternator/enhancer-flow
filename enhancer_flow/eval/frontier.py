"""NFE-vs-quality frontier driver — the Phase 3/4 headline figure (plan section 6).

Samples a trained generator at a range of NFE budgets and scores each setting on
the SAME metrics, then assembles the Pareto curve of NFE vs quality. This is the
single image that answers the second half of the central question.

Points on the curve:
  - many-step ODE (e.g. 100, 50, 20, 10, 5, 2 steps)  -> the flow's own frontier
  - 1-step distilled student (``train_accel``)         -> the acceleration payoff
  - flow-map student(s) at 1/2/4 jumps (``train_flowmap``)

  - AR, masked diffusion, discrete FM and one-step reflow readout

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
All metrics use discrete sequences after each sampler’s decoding rule — an ODE's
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
from .metrics import control_metrics, fbd, jensen_shannon, kmer_spectrum, nfe_quality_frontier

# Per-method fold_in ids so the random stream of one (method, steps, seed) point
# never depends on which other points were requested.
_METHOD_ID = {"ode": 0, "distilled": 1, "flow_map": 2, "ar": 3, "diffusion": 4, "dfm": 5, "reflow": 6}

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
@nnx.jit(static_argnames=("seq_len", "num_steps", "cfg_weight", "guidance_space", "legacy", "unconditional", "log_concentration"))
def _ode_ids(model, key, cond, *, seq_len, num_steps, cfg_weight, guidance_space, legacy, unconditional, log_concentration):
    if cfg_weight is None:
        v_fn = make_plain_velocity(model, legacy=legacy, unconditional=unconditional)
    else:
        v_fn = make_cfg_velocity(model, weight=cfg_weight, guidance_space=guidance_space, legacy=legacy)
    x = generate(v_fn, key, cond, seq_len, num_steps=num_steps, log_concentration=log_concentration)
    return x.argmax(-1).astype(jnp.int32)  # hard ids, same as every other method


@nnx.jit
def _plain_logits(model, x, t, cond):
    return model(x, t, cond)


@jax.jit
def _legacy_update(x, t, logits, dt):
    from ..flows.paths import vector_field_from_logits
    from ..flows.sampler import project_to_simplex
    velocity = vector_field_from_logits(logits, x, t, legacy=True)
    return project_to_simplex(x + dt * velocity)


def _legacy_plain_ids(model, key, cond, *, seq_len, num_steps):
    """Reuse one compiled beta-CDF update across every legacy plain step count."""
    from ..flows.sampler import sample_prior
    x = sample_prior(key, len(cond), seq_len)
    dt = jnp.float32(1.0 / num_steps)
    for i in range(num_steps):
        t = jnp.full((len(cond),), i * dt)
        x = _legacy_update(x, t, _plain_logits(model, x, t, cond), dt)
    return x.argmax(-1).astype(jnp.int32)


@nnx.jit(static_argnames=("seq_len",))
def _one_step_ids(student, key, cond, *, seq_len):
    from ..accel.distillation import one_step_generate
    return one_step_generate(student, key, cond, seq_len)


@nnx.jit(static_argnames=("seq_len", "num_steps", "cfg_weight"))
def _flow_map_ids(model, key, cond, *, seq_len, num_steps, cfg_weight):
    from ..accel.flow_map import flow_map_generate
    return flow_map_generate(model, key, cond, seq_len, num_steps=num_steps, cfg_weight=cfg_weight)


@nnx.jit(static_argnames=("seq_len", "num_steps", "method"))
def _baseline_ids(model, key, cond, *, seq_len, num_steps, method):
    from ..flows.discrete_diffusion import diffusion_sample
    from ..flows.discrete_fm import dfm_sample
    from ..models import ar_sample
    if method == "ar":
        return ar_sample(model, key, cond, seq_len)
    sample = {"dfm": dfm_sample, "diffusion": diffusion_sample}[method]
    return sample(model, key, cond, seq_len, num_steps=num_steps)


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

    train_rows: set[bytes] | None = None
    second_oracle: object | None = None
    save_predictions: bool = False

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
    if ids.ndim != 2 or len(ids) < 2 or ids.min() < 0 or ids.max() >= len(ALPHABET):
        raise ValueError("Expected at least two complete sequences of canonical bases")
    seqs = _ids_to_seqs(ids)
    pred, gen_emb = oracle_outputs(oracle, ids)
    if stats is not None:
        pred = pred * np.array(stats["std"]) + np.array(stats["mean"])
    metrics = {
        "fbd": fbd(gen_emb, ref.emb),
        **control_metrics(pred, target),
        "unique_fraction": len(set(seqs)) / len(seqs),
        "kmer_js": {k: jensen_shannon(kmer_spectrum(seqs, k), spec)
                    for k, spec in ref.kmer_spectra.items()},
        "gc_mean": float(np.mean([(s.count("G") + s.count("C")) / len(s) for s in seqs])),
    }
    if ref.train_rows is not None:
        metrics["train_exact_fraction"] = float(np.mean(
            [row.tobytes() in ref.train_rows for row in ids.astype(np.uint8)]))
    if ref.second_oracle is not None:
        other, _ = oracle_outputs(ref.second_oracle, ids)
        if stats is not None:
            other = other * np.array(stats["std"]) + np.array(stats["mean"])
        metrics.update({"secondary_" + k: v for k, v in control_metrics(other, target).items()})
    if ref.save_predictions:
        metrics["predictions"] = pred.tolist()
        if ref.second_oracle is not None:
            metrics["secondary_predictions"] = other.tolist()
    if pwms:
        from .motifs import motif_enrichment
        enr = motif_enrichment(seqs, ref.seqs, pwms)
        # summarize: mean |log2_ratio| over motifs (0 = recovers all TF programs)
        metrics["motif_mean_abs_log2ratio"] = float(
            np.mean([abs(d["log2_ratio"]) for d in enr.values()])
        )
        metrics["motif_enrichment"] = enr
    return metrics


def unseen_indices(train, holdout, n, seed):
    """Sample distinct holdout pairs absent from the train conditions."""
    seen = set(map(tuple, train))
    unique = {}
    for i, pair in enumerate(map(tuple, holdout)):
        if pair not in seen:
            unique.setdefault(pair, i)
    return np.sort(np.random.default_rng(seed).choice(list(unique.values()), n, replace=False))


def mae_references(pred, target, n: int) -> dict:
    """Real-data comparators in the same units as generated MAE, never bounds."""
    target = np.asarray(target, np.float32)
    scores = control_metrics(pred, target)
    if target.ndim == 2:
        return {"paired_real": scores["on_target_mae"], "random_real": scores["shuffled_mae"],
                "n_real": len(pred)}
    out = {"random_real": scores["on_target_mae"], "n_real": len(pred)}
    if n <= len(pred):
        err = np.abs(pred - target).mean(axis=-1)
        out.update(best_n_real=float(np.sort(err)[:n].mean()), n=n)
    return out


def real_data_mae_floors(oracle, real_ids: np.ndarray, target, n: int) -> dict:
    pred, _ = oracle_outputs(oracle, np.asarray(real_ids))
    return mae_references(pred, target, n)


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
    ode_label="dirichlet_ode", legacy=False, unconditional=False, log_concentration=False,
    distilled_label="distilled_1step", baseline=None, baseline_method=None, baseline_steps=(),
    seeds=(0,), pwms=None, verbose: bool = True, progress=None,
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
        if progress is not None:
            progress(rows[-1])
        if verbose:
            print(msg)

    for seed in seeds:
        for steps in nfe_list:
            sk = _point_key(key, seed, "ode", steps)
            def sample_ode():
                if legacy and cfg_w is None and not unconditional and not log_concentration:
                    return _legacy_plain_ids(model, sk, cond, seq_len=seq_len, num_steps=steps)
                return _ode_ids(model, sk, cond, seq_len=seq_len, num_steps=steps,
                                cfg_weight=cfg_w, guidance_space=guidance_space,
                                legacy=legacy, unconditional=unconditional, log_concentration=log_concentration)

            ids, wall = _timed(sample_ode, ("ode", steps), warmed)
            m = evaluate_sample_set(ids, oracle, ref, target, stats, pwms)
            m.update({"method": ode_label, "steps": steps, "nfe": effective_nfe(steps, cfg_w),
                      "guided": cfg_w is not None, "cfg_weight": cfg_w, "seed": seed,
                      "wall_s": round(wall, 4)})
            rows.append(m)
            log(f"  [seed {seed}] {ode_label} steps={steps:>4} (NFE={m['nfe']:>4}): "
                f"FBD={m['fbd']:.3f}  MAE={m['on_target_mae']:.3f}")

        if distilled is not None:
            stream = "reflow" if distilled_label == "reflow_1step" else "distilled"
            sk = _point_key(key, seed, stream, 1)
            ids, wall = _timed(lambda: _one_step_ids(distilled, sk, cond, seq_len=seq_len),
                               ("distilled", 1), warmed)
            m = evaluate_sample_set(ids, oracle, ref, target, stats, pwms)
            m.update({"method": distilled_label, "steps": 1, "nfe": 1, "guided": False,
                      "cfg_weight": None, "baked_cfg_weight": distilled_baked_cfg,
                      "seed": seed, "wall_s": round(wall, 4)})
            rows.append(m)
            log(f"  [seed {seed}] {distilled_label}: FBD={m['fbd']:.3f}  MAE={m['on_target_mae']:.3f}")

        if baseline is not None:
            for steps in ([seq_len] if baseline_method == "ar" else baseline_steps):
                sk = _point_key(key, seed, baseline_method, steps)
                ids, wall = _timed(
                    lambda: _baseline_ids(baseline, sk, cond, seq_len=seq_len,
                                          num_steps=steps, method=baseline_method),
                    (baseline_method, steps), warmed)
                m = evaluate_sample_set(ids, oracle, ref, target, stats, pwms)
                m.update(method=baseline_method, steps=steps, nfe=steps, guided=False,
                         cfg_weight=None, seed=seed, wall_s=round(wall, 4))
                rows.append(m)
                log(f"  [seed {seed}] {baseline_method} NFE={steps}: "
                    f"FBD={m['fbd']:.3f}  MAE={m['on_target_mae']:.3f}")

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


_CONTROL = ("on_target_mae", "dev_mean", "hk_mean", "dev_mae", "hk_mae", "specificity",
            "pairing_gain", "shuffled_mae")
_SCALARS = ("fbd", "gc_mean", "wall_s", "motif_mean_abs_log2ratio", "unique_fraction",
            "train_exact_fraction", *_CONTROL, *("secondary_" + k for k in _CONTROL))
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
        if len({r["seed"] for r in rs}) != len(rs) or any(
                len({r.get(k) for r in rs}) > 1 for k in _STATIC):
            raise ValueError("Duplicate seed or incompatible settings within one frontier point")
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
    objectives = ("nfe", "fbd", "on_target_mae")
    joint = [p for p in points if not any(
        all(q[k] <= p[k] for k in objectives) and any(q[k] < p[k] for k in objectives)
        for q in points)]
    return {"pareto_nfe_fbd_mae": [{k: p[k] for k in ("method", *objectives)} for p in joint],
            "meta": {"nfe_convention": NFE_CONVENTION, **(meta or {})},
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
    out.write_text(json.dumps(result, indent=2, allow_nan=False, default=_json_default))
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
                "seed", "extra", "cond_drop_prob", "teacher_dir", "teacher_nfe", "conditional", "guidance_space", "fm_parametrization", "fm_cfg_weight", "mode")


def read_run_config(ckpt_dir, config_path=None):
    """A ``Config`` carrying the architecture/sampling fields saved next to a run's
    checkpoints (``<ckpt_dir>/config.yaml``)."""
    from etils import epath
    from omegaconf import OmegaConf
    from ..config import Config

    cfg = Config()
    path = epath.Path(ckpt_dir).resolve() / "config.yaml"
    if config_path:
        path = epath.Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint configuration {path}")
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


def _budgets(value):
    steps = _csv(value)
    if not steps or min(steps) < 1 or len(set(steps)) != len(steps):
        raise ValueError("Step counts must be unique and positive")
    return steps


def run_real(a) -> dict:
    from ..data.deepstarr import load_deepstarr
    from ..oracle import pearson_per_task
    from ..train_baseline import build_baseline

    seeds = _csv(a.seeds)
    if not seeds or len(set(seeds)) != len(seeds) or a.n < 2 or a.n_real < 0 or a.n_real == 1:
        raise ValueError("Use distinct seeds, n >= 2, and n_real = 0 or >= 2")
    if normalize_cfg(a.flow_map_cfg_weight) is not None:
        raise ValueError("These maps have no trained null branch. Leave runtime map guidance off.")
    if a.cfg_sweep and (a.also_plain or a.also_log_grid):
        raise ValueError("Use a separate run for the CFG sweep and grid comparisons")
    weights = _csv(a.cfg_sweep, float) if a.cfg_sweep else [a.cfg_weight]
    if not weights or len(set(weights)) != len(weights) or not np.isfinite(weights).all():
        raise ValueError("Specify distinct finite guidance weights")
    model, cfg = load_denoiser(a.ckpt)
    if cfg.mode:
        raise ValueError("--ckpt must point to a Phase 1 or 2 denoiser")
    if cfg.conditional and any(w != 1 for w in weights) and not 0 < cfg.cond_drop_prob < 1:
        raise ValueError("Runtime CFG requires a teacher trained on conditional and null examples")
    if not cfg.conditional and (normalize_cfg(a.cfg_weight) is not None or a.also_plain or a.cfg_sweep):
        raise ValueError("Unconditional checkpoints only support plain sampling")
    seq_len = cfg.seq_len
    oracle = load_oracle(a.oracle_dir, seq_len, a.oracle_variant)
    splits = load_deepstarr(a.data_dir, download=a.download)
    holdout = splits[a.split]
    if seq_len != holdout.seq_len or a.n_real > len(holdout):
        raise ValueError("Invalid sequence length or reference size")
    if a.cond_mode == "real" and a.n > len(holdout):
        raise ValueError("More requested pairs than held-out rows")
    rng = np.random.default_rng(0)
    rows_idx = np.arange(len(holdout))
    if 0 < a.n_real < len(holdout):
        rows_idx = np.sort(rng.choice(len(holdout), a.n_real, replace=False))
    real_ids = holdout.indices[rows_idx].astype(np.int32)
    real_pred, real_emb = oracle_outputs(oracle, real_ids)
    ref = RealReference.build(_ids_to_seqs(real_ids), real_emb)
    ref.save_predictions = a.save_predictions
    if a.unseen_pairs and a.cond_mode != "real":
        raise ValueError("--unseen_pairs requires --cond_mode real")
    ref.train_rows = {row.tobytes() for row in splits["train"].indices.astype(np.uint8)}
    real_labels = holdout.conditions[rows_idx]
    references = {"gc_mean": float(np.isin(real_ids, [1, 2]).mean()),
                  "pearson": pearson_per_task(real_pred, real_labels),
                  "oracle_mae": control_metrics(real_pred, real_labels)["on_target_mae"]}
    if a.second_oracle_dir:
        ref.second_oracle = load_oracle(a.second_oracle_dir, seq_len, 1 - a.oracle_variant)
        pred2, _ = oracle_outputs(ref.second_oracle, real_ids)
        references["secondary_pearson"] = pearson_per_task(pred2, real_labels)
    # Independent validation draws give a finite-sample reference for FBD.
    if a.split == "test" and a.n <= len(splits["val"]):
        fbd_ref = []
        for seed in seeds:
            idx = np.random.default_rng(seed).choice(len(splits["val"]), a.n, replace=False)
            _, emb = oracle_outputs(oracle, splits["val"].indices[idx].astype(np.int32))
            fbd_ref.append(fbd(emb, real_emb))
        references["val_vs_test_fbd"] = fbd_ref
    print(f"[frontier] real reference: {len(real_ids)} {a.split} sequences, {references}")

    sel = None
    if a.cond_mode == "target":
        target = np.array([a.target_dev, a.target_hk], np.float32)
        cond = np.tile(target, (a.n, 1))
        floors = mae_references(real_pred, target, a.n)
        references["target_support_within_0.25_each"] = {
            name: int((np.abs(ds.conditions - target) <= 0.25).all(axis=1).sum())
            for name, ds in splits.items() if a.split == "test" or name != "test"}
    else:
        if a.unseen_pairs:
            sel = unseen_indices(splits["train"].conditions, holdout.conditions, a.n, a.condition_seed)
        else:
            sel = np.sort(np.random.default_rng(a.condition_seed).choice(len(holdout), a.n, replace=False))
        cond = target = holdout.conditions[sel].astype(np.float32)
        paired, _ = oracle_outputs(oracle, holdout.indices[sel].astype(np.int32))
        floors = mae_references(paired, target, a.n)
    cond = jnp.asarray(cond)
    args = model, oracle, jax.random.key(a.seed), cond, seq_len, ref, target
    cfg_w = normalize_cfg(a.cfg_weight)
    rows = []
    provenance = {}
    progress_path = Path(a.progress) if a.progress else None
    if progress_path is not None:
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        # Refuse to mix sampling runs from two invocations in the same journal.
        progress_path.touch(exist_ok=False)

    def save_progress(row):
        if progress_path is not None:
            with progress_path.open("a") as fp:
                fp.write(json.dumps(row, allow_nan=False, default=_json_default) + "\n")

    def record(label, path, student, *, teacher=False):
        if label in provenance or student.seq_len != seq_len or student.cond_dim != cfg.cond_dim:
            raise ValueError(f"Duplicate or incompatible checkpoint for {label}")
        if teacher and Path(student.teacher_dir).resolve() != Path(a.ckpt).resolve():
            raise ValueError(f"{label} came from a different teacher: {student.teacher_dir}")
        provenance[label] = {"path": str(path), "train_seed": student.seed}
        if teacher or student.mode == "bootstrap":
            training_field = student.extra.get("field", "legacy")
            provenance[label]["training_field"] = training_field
            provenance[label]["objective_version"] = student.extra.get("objective_version", 1)
            if training_field != ("legacy" if a.legacy_field else "analytic"):
                print(f"[frontier] WARNING: {label} trained with the {training_field} field, "
                      "which differs from the selected teacher sampler.")
        if teacher:
            provenance[label]["teacher_weight"] = student.fm_cfg_weight or 1.0
            if normalize_cfg(student.fm_cfg_weight or None) != cfg_w:
                print(f"[frontier] {label} uses teacher w={student.fm_cfg_weight or 1.0}. "
                      "Compare to the corresponding ODE weight.")

    record("dirichlet_ode", a.ckpt, cfg)
    if a.distilled or a.reflow:
        for path, mode, label in ((a.distilled, "distill", "distilled_1step"),
                                  (a.reflow, "reflow", "reflow_1step")):
            if not path:
                continue
            student, scfg = load_denoiser(path)
            if scfg.mode != mode:
                raise ValueError(f"Expected {mode} checkpoint at {path}")
            record(label, path, scfg, teacher=True)
            provenance[label]["teacher_steps"] = scfg.teacher_nfe
            rows += run_frontier(*args, seeds=seeds, progress=save_progress, distilled=student, distilled_label=label,
                                 distilled_baked_cfg=scfg.fm_cfg_weight or None)

    for path in a.flow_map or []:
        fmap, fcfg = load_flow_map(path)
        label = f"flow_map_{fcfg.mode}_{fcfg.fm_parametrization}"
        record(label, path, fcfg, teacher=fcfg.mode != "bootstrap")
        jumps = _budgets(a.flow_map_nfe)
        if fcfg.mode in ("endpoint", "consistency") and not a.include_untrained_jumps:
            # These objectives only query the network with destination time 1.
            jumps = [j for j in jumps if j == 1]
            if not jumps:
                raise ValueError(f"{label} only trained for terminal jumps, include 1 in --flow_map_nfe")
        rows += run_frontier(*args, seeds=seeds, progress=save_progress, flow_map=fmap, flow_map_nfe=jumps,
                             flow_map_baked_cfg=fcfg.fm_cfg_weight or None, flow_map_label=label)

    for spec in a.baseline or []:
        path, _, config = spec.partition("=")
        bcfg = read_run_config(path, config)
        method = bcfg.mode
        baseline = load_params(build_baseline(method, bcfg), path)
        record(method, path, bcfg)
        provenance[method]["config"] = config or str(Path(path) / "config.yaml")
        rows += run_frontier(*args, seeds=seeds, progress=save_progress, baseline=baseline, baseline_method=method,
                             baseline_steps=_budgets(a.baseline_steps))

    weights = [("dirichlet_ode", cfg_w)]
    if a.cfg_sweep:
        sweep = _csv(a.cfg_sweep, float)
        if not cfg.conditional or not sweep or len(sweep) != len(set(sweep)) or not np.isfinite(sweep).all():
            raise ValueError("CFG sweep requires a conditional model and distinct finite weights")
        weights = [(f"dirichlet_ode_w{w:g}", normalize_cfg(w)) for w in sweep]
    if a.also_plain and cfg_w is not None:
        weights.append(("dirichlet_ode_plain", None))
    if a.also_log_grid:
        weights.append(("dirichlet_ode_log_grid", cfg_w))
    for label, weight in weights:
        rows += run_frontier(*args, seeds=seeds, progress=save_progress, nfe_list=_budgets(a.nfe), cfg_weight=weight,
                             guidance_space=cfg.guidance_space, legacy=a.legacy_field,
                             unconditional=not cfg.conditional, ode_label=label,
                             log_concentration=label == "dirichlet_ode_log_grid")
    meta = {"n": a.n, "seeds": seeds, "seed": a.seed, "cond_mode": a.cond_mode,
            "split": a.split, "condition_seed": a.condition_seed, "unseen_pairs": a.unseen_pairs,
            "requests": target.tolist() if a.save_predictions else None,
            "condition_indices": sel, "target": target.tolist() if sel is None else None,
            "cfg_weight": None if a.cfg_sweep else cfg_w, "ode_weights": dict(weights), "ckpt": str(a.ckpt), "guidance_space": cfg.guidance_space,
            "legacy_plain_execution": "separate kernels" if a.legacy_field else None,
            "field": "legacy" if a.legacy_field else "analytic", "conditional": cfg.conditional,
            "distilled": a.distilled, "flow_map": a.flow_map, "oracle_dir": str(a.oracle_dir),
            "oracle_variant": a.oracle_variant, "second_oracle_dir": a.second_oracle_dir,
            "n_real": len(real_ids), "units": "standardized (dev, hk)", "checkpoints": provenance,
            "jax": jax.__version__, "device": jax.devices()[0].device_kind}
    result = build_result(rows, meta)
    result["mae_floors"] = floors
    result["references"] = references
    return result


def backfill_floors(json_path: str | Path, data_dir: str = "./data_cache") -> dict:
    """Add ``mae_floors`` to an existing frontier JSON without re-sampling any model,
    using the oracle / target / n / real-subsample recorded in its ``meta``."""
    from ..data.deepstarr import load_deepstarr

    path = Path(json_path)
    result = json.loads(path.read_text())
    meta = result["meta"]
    seq_len = read_run_config(meta["ckpt"]).seq_len
    oracle = load_oracle(meta["oracle_dir"], seq_len, meta["oracle_variant"])
    test = load_deepstarr(data_dir, download=False)[meta.get("split", "test")]
    ids = test.indices.astype(np.int32)
    if meta["n_real"] != len(ids):                      # same subsample run_real drew
        rng = np.random.default_rng(0)
        ids = ids[np.sort(rng.choice(len(test), meta["n_real"], replace=False))]
    if meta.get("cond_mode") != "target" or meta.get("target") is None:
        raise SystemExit("backfill only supports cond_mode=target runs")
    result["mae_floors"] = real_data_mae_floors(oracle, ids, np.array(meta["target"]), meta["n"])
    write_result(result, path)
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Sample at several NFE budgets and score the frontier.")
    ap.add_argument("--ckpt", help="teacher/flow run's <run>/checkpoints (ema_state + config.yaml)")
    ap.add_argument("--progress", metavar="JSONL", help="journal each completed sampling row to a new file")
    ap.add_argument("--reflow", help="reflow checkpoint, decoded once at t=0")
    ap.add_argument("--baseline", action="append", metavar="DIR[=CONFIG]",
                    help="repeat per baseline, pass external YAML for legacy runs")
    ap.add_argument("--baseline_steps", default="1,2,4,20,100")
    ap.add_argument("--legacy_field", action="store_true", help="replay the finite-difference teacher")
    ap.add_argument("--also_log_grid", action="store_true", help="compare log-spaced concentration at equal NFE")
    ap.add_argument("--cfg_sweep", help="comma-separated ODE guidance weights")
    ap.add_argument("--include_untrained_jumps", action="store_true",
                    help="historical replay only, allow nonterminal queries on terminal-only students")
    ap.add_argument("--also_plain", action="store_true", help="add w=1 ODE with same seeds")
    ap.add_argument("--second_oracle_dir", help="cross-check MAE using the other oracle variant")
    ap.add_argument("--distilled", default=None, help="1-step student's checkpoints dir (train_accel)")
    ap.add_argument("--flow_map", nargs="+", default=None, help="flow-map student checkpoints dir(s)")
    ap.add_argument("--oracle_dir", default="runs/oracle_v1", help="held-out scoring oracle checkpoint dir")
    ap.add_argument("--oracle_variant", type=int, choices=(0, 1), default=1)
    ap.add_argument("--data_dir", default="./data_cache")
    ap.add_argument("--download", action="store_true", help="download DeepSTARR if missing")
    ap.add_argument("--out", default=None, help="JSON path (default runs/frontier.json; smoke: frontier_smoke.json)")
    ap.add_argument("--plot", default=None, help="also render the figure to this PNG path")
    ap.add_argument("--nfe", default="100,50,20,10,5,2", help="ODE step counts")
    ap.add_argument("--flow_map_nfe", default="1,2,4", help="flow-map jump counts")
    ap.add_argument("--cfg_weight", type=float, default=1.0,
                    help="runtime CFG weight for the ODE (1 = plain conditional). Set it to the "
                         "students' fm_cfg_weight for a like-for-like comparison")
    ap.add_argument("--flow_map_cfg_weight", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--n", type=int, default=512, help="sequences per point")
    ap.add_argument("--n_real", type=int, default=0, help="subsample the real test set (0 = all)")
    ap.add_argument("--seeds", default="0,1,2", help="sampling seeds; each point is their mean ± std")
    ap.add_argument("--seed", type=int, default=0, help="base PRNG seed")
    ap.add_argument("--split", choices=("val", "test"), default="test",
                    help="use validation to select budgets before scoring the test split")
    ap.add_argument("--save_predictions", action="store_true", help="retain ordered per-request scores in raw rows")
    ap.add_argument("--unseen_pairs", action="store_true", help="sample unique condition pairs absent from training")
    ap.add_argument("--condition_seed", type=int, default=0,
                    help="fixed subset of requests, independent of generation and reference sampling")
    ap.add_argument("--cond_mode", choices=("target", "real"), default="target",
                    help="target: all samples request (target_dev, target_hk); real: each requests "
                         "a held-out condition (FBD uses the corresponding reference split)")
    ap.add_argument("--target_dev", type=float, default=1.5, help="standardized units")
    ap.add_argument("--target_hk", type=float, default=-1.0, help="standardized units")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--backfill_floors", default=None, metavar="JSON",
                    help="add real-data MAE floors to an existing frontier JSON (no sampling), "
                         "then re-plot to --plot if given")
    a = ap.parse_args(argv)

    if a.backfill_floors:
        result = backfill_floors(a.backfill_floors, a.data_dir)
        print(f"[frontier] mae_floors: {result['mae_floors']}")
        if a.plot:
            from .plot_frontier import plot_frontier
            print(f"[frontier] plotted {plot_frontier(result, a.plot)}")
        return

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
