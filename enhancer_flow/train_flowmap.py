"""Phase 4 flow-map training (Advanced frontier): 1-2 NFE generation.

Same layout as ``enhancer_flow.train_accel``: the teacher is the checkpoint dir written by
``train.py`` (``<run>/checkpoints``, holding ``<step>/{state,ema_state}`` and
``config.yaml``); its EMA weights are loaded and its architecture is inherited. The
student is a ``FlowMapDiT`` (two-time map head), so it can't be copied from the teacher
and starts from a fresh init. The student's EMA is saved as ``ema_state`` next to
``state`` plus ``config.yaml`` in ``cfg.ckpt_dir``, the same layout as train.py.

Four modes. The first three distill a trained teacher; ``bootstrap`` is TEACHER-FREE
(the map teaches itself via the semigroup property):

  - lmm         : Lagrangian flow-map matching (tangent condition, JVP target)
  - consistency : anchored MSE endpoint consistency (EMA target)
  - endpoint    : anchored cross-entropy endpoint consistency
  - bootstrap   : teacher-free semigroup self-distillation (no denoiser needed)

Two parametrizations (``fm_parametrization``): ``endpoint`` (Roos 2026, default,
recommended for discrete data) or ``velocity`` (Boffi-style residual map).

``fm_cfg_weight>0`` distills a GUIDED teacher, so the guidance is baked into the student
and it stays controllable at 1-2 NFE. Sample from it with ``cfg_weight=None``: the
student never sees a dropped condition in training, so its null token is untrained and
guiding it again would be wrong. Ignored by ``bootstrap``.

    python -m enhancer_flow.train_flowmap +experiment=phase4_flowmap mode=endpoint \
        teacher_dir=runs/<timestamp>/phase2_cond_cfg/checkpoints
    python -m enhancer_flow.train_flowmap +experiment=phase4_flowmap mode=bootstrap

Smoke (synthetic, CPU, no wandb, random-init teacher):
    python -m enhancer_flow.train_flowmap +experiment=smoke mode=lmm
    python -m enhancer_flow.train_flowmap +experiment=smoke mode=consistency
    python -m enhancer_flow.train_flowmap +experiment=smoke mode=endpoint
    python -m enhancer_flow.train_flowmap +experiment=smoke mode=bootstrap

Framing: the exploratory frontier on discrete-simplex data. The METHOD (simplex /
categorical flow maps) is established prior art (Roos et al. 2026; Potaptchik et
al. 2026; Davis et al. 2025; Stark et al. 2024 1-step distillation); the project's
contribution is the application + controllability-NFE frontier. Report honestly.
"""

from __future__ import annotations

import logging
import time

import hydra
import jax
import jax.numpy as jnp
import numpy as np
from etils import epath
from flax import nnx
from omegaconf import OmegaConf

from .accel.flow_map import (
    bootstrap_distill_step, consistency_distill_step, endpoint_consistency_step,
    flow_map_generate, lmm_distill_step,
)
from .config import Config, register_configs
from .data import ConditionSpec
from .models.flow_map import FlowMapDiT
from .tracking import init_tracking
from .train import count_parameters, load_datasets, save_checkpoint
from .train_accel import inherit_teacher_config, load_teacher
from .training import build_optimizer, update_ema

log = logging.getLogger(__name__)
# Orbax checkpointing logs verbosely via the absl logger; silence INFO-level noise.
logging.getLogger("absl").setLevel(logging.WARNING)

MODES = ("lmm", "consistency", "endpoint", "bootstrap")
TEACHER_FREE = ("bootstrap",)
EMA_TARGET_MODES = ("consistency", "endpoint", "bootstrap")  # step needs an EMA target network


def build_flow_map(cfg: Config, cond_spec: ConditionSpec, seed: int) -> FlowMapDiT:
    return FlowMapDiT(
        seq_len=cfg.seq_len, d_model=cfg.d_model, n_blocks=cfg.n_blocks, n_heads=cfg.n_heads,
        conv_layers=cfg.conv_layers, cond_dim=cond_spec.dim, is_vector_cond=cond_spec.is_vector,
        num_classes=cond_spec.num_classes, parametrization=cfg.fm_parametrization,
        rngs=nnx.Rngs(seed),
    )


def _make_step(mode: str, cfg: Config):
    """Return ``step(teacher, student, target, opt, x1_ids, cond, key) -> loss``.

    The per-mode update functions are already ``nnx.jit``; this only binds the config and
    drops the arguments a mode doesn't use (``teacher`` for bootstrap, ``target`` for lmm).
    """
    cfg_weight = cfg.fm_cfg_weight or None  # >0 -> distill the GUIDED teacher

    if mode == "lmm":
        return lambda teacher, student, target, opt, x1, cond, key: lmm_distill_step(
            student, opt, teacher, x1, cond, key, cfg_weight=cfg_weight)
    if mode == "consistency":
        return lambda teacher, student, target, opt, x1, cond, key: consistency_distill_step(
            student, target, opt, teacher, x1, cond, key, cfg_weight=cfg_weight)
    if mode == "endpoint":
        return lambda teacher, student, target, opt, x1, cond, key: endpoint_consistency_step(
            student, target, opt, teacher, x1, cond, key, cfg_weight=cfg_weight)
    if mode == "bootstrap":
        return lambda _, student, target, opt, x1, cond, key: bootstrap_distill_step(
            student, target, opt, x1, cond, key)
    raise ValueError(f"unknown mode {mode}")


def run(mode: str, cfg: Config) -> None:
    smoke = cfg.run_name == "smoke"
    teacher_free = mode in TEACHER_FREE
    teacher_dir = epath.Path(cfg.teacher_dir).resolve() if cfg.teacher_dir else None
    if smoke:
        teacher_dir = None  # random-init teacher
        cfg.dataset, cfg.conditional = "synthetic", True
        cfg.seq_len, cfg.d_model, cfg.n_blocks, cfg.n_heads = 64, 64, 2, 4
        cfg.batch_size, cfg.accel_steps = 16, 20
    elif teacher_free:
        if teacher_dir is not None:
            print(f"[flowmap] mode={mode} is teacher-free; ignoring teacher_dir={teacher_dir}")
            teacher_dir = None
    elif teacher_dir is None:
        raise SystemExit("teacher_dir=<run>/checkpoints is required (the dir written by "
                         f"enhancer_flow.train) for mode={mode}; mode=bootstrap needs none")
    else:
        inherit_teacher_config(cfg, teacher_dir)
    if not teacher_free and not cfg.conditional:
        raise SystemExit("flow-map distillation needs a conditional (CFG-trained) teacher; "
                         "got conditional=false")
    if teacher_free:
        cfg.teacher_dir = ""
    if teacher_free and cfg.fm_cfg_weight:
        print(f"[flowmap] mode={mode} has no teacher to guide; ignoring fm_cfg_weight={cfg.fm_cfg_weight}")
        cfg.fm_cfg_weight = 0.0

    cfg.total_steps = cfg.accel_steps  # build_optimizer / ckpt step follow the flow-map stage
    cfg.run_name = f"{cfg.run_name}_{mode}_{cfg.fm_parametrization}"
    tracker = init_tracking(cfg, smoke=smoke, job_type=f"flowmap_{mode}")

    splits = load_datasets(cfg)
    train_ds = splits.train
    if len(train_ds) < cfg.batch_size:
        raise SystemExit(f"batch_size={cfg.batch_size} exceeds the {len(train_ds)} train sequences")
    teacher = None if teacher_free else load_teacher(cfg, splits.cond_spec, teacher_dir)

    student = build_flow_map(cfg, splits.cond_spec, cfg.seed + 1)
    opt = nnx.Optimizer(student, build_optimizer(cfg), wrt=nnx.Param)
    ema_state = jax.tree.map(jnp.copy, nnx.state(student, nnx.Param))
    # The EMA target network is just the student's EMA, so a single EMA serves both the
    # consistency/bootstrap targets and the saved ``ema_state``.
    target = None
    if mode in EMA_TARGET_MODES:
        target = build_flow_map(cfg, splits.cond_spec, cfg.seed + 1)
        nnx.update(target, ema_state)
    step_fn = _make_step(mode, cfg)

    cfg_weight = cfg.fm_cfg_weight or None
    teach_str = "teacher-free" if teacher_free else (
        f"guided teacher (w={cfg_weight})" if cfg_weight else "plain teacher")
    print(f"[flowmap:{mode}] {count_parameters(student) / 1e6:.2f}M params, L={cfg.seq_len}, "
          f"param={cfg.fm_parametrization}, {teach_str}, ema_decay={cfg.ema_decay}")

    key, t0, losses, step = jax.random.key(cfg.seed), time.time(), [], 0
    while step < cfg.total_steps:
        for batch in train_ds.iter_batches(cfg.batch_size, shuffle=True, seed=cfg.seed + step):
            x1_ids = jnp.asarray(batch["x1"]).argmax(-1)
            cond = jnp.asarray(batch["cond"])
            key, sk = jax.random.split(key)
            loss = step_fn(teacher, student, target, opt, x1_ids, cond, sk)
            ema_state = update_ema(ema_state, nnx.state(student, nnx.Param), cfg.ema_decay)
            if target is not None:
                nnx.update(target, ema_state)
            losses.append(float(loss))

            step += 1
            if step % cfg.log_every == 0 or (smoke and step % 5 == 0):
                window = float(np.mean(losses[-cfg.log_every:]))
                print(f"  step {step:>6} | loss {window:.5f}")
                tracker.log({f"train/{mode}_loss": window}, step=step)
            if step >= cfg.total_steps:
                break

    final = float(np.mean(losses[-5:]))
    wall = time.time() - t0
    print(f"[done:{mode}] final loss {final:.5f} in {wall:.1f}s")
    tracker.summary({"final_loss": final, "wall_seconds": wall})

    # Generation sanity with the EMA weights (what gets used downstream). Guidance, if
    # any, is already baked into the student, so sample plain (cfg_weight=None).
    ema_model = build_flow_map(cfg, splits.cond_spec, cfg.seed + 1)
    nnx.update(ema_model, ema_state)
    cond0 = jnp.asarray(splits.val.conditions[:8], dtype=jnp.float32)
    jumps = (1,) if mode in ("endpoint", "consistency") else (1, 2)
    gens = {n: flow_map_generate(ema_model, jax.random.key(99), cond0, cfg.seq_len, num_steps=n)
            for n in jumps}
    print("  EMA gen shapes", {n: g.shape for n, g in gens.items()})
    tracker.finish()

    if not smoke:
        cfg.extra = {**cfg.extra, "field": "analytic", "objective_version": 2}
        save_checkpoint(cfg, student, ema_state)
        with open(epath.Path(cfg.ckpt_dir).resolve() / "config.yaml", "w") as f:
            OmegaConf.save(cfg, f, resolve=True)  # same layout as train.py
    else:
        assert np.isfinite(final) and gens[1].shape == (8, cfg.seq_len)
        print(f"[smoke] PASS — {mode}/{cfg.fm_parametrization} flow map trains and samples at {jumps}")


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: Config) -> None:
    print(OmegaConf.to_yaml(cfg))
    print(
        f"[config] {cfg.run_name} | dataset={cfg.dataset} | L={cfg.seq_len} "
        f"| d_model={cfg.d_model} | steps={cfg.accel_steps}"
    )
    mode = cfg.mode
    if mode not in MODES:
        raise SystemExit(f"mode must be one of {MODES}, got {mode!r}")
    run(mode, cfg)


if __name__ == "__main__":
    register_configs()
    main()
