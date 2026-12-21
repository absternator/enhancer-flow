"""Phase 3 acceleration: distill / reflow a trained teacher (from ``enhancer_flow.train``).

The teacher is the checkpoint dir written by ``train.py`` (``<run>/checkpoints``, holding
``<step>/{state,ema_state}`` and ``config.yaml``); its EMA weights are loaded and its
architecture is inherited so the student matches. The student starts from the teacher.

    python -m enhancer_flow.train_accel +experiment=phase3_accel mode=distill \
        teacher_dir=runs/<timestamp>/phase2_cond_cfg/checkpoints
    python -m enhancer_flow.train_accel +experiment=phase3_accel mode=reflow \
        teacher_dir=runs/<timestamp>/phase2_cond_cfg/checkpoints

Smoke (synthetic, CPU, no wandb, random-init teacher):
    python -m enhancer_flow.train_accel +experiment=smoke mode=distill
    python -m enhancer_flow.train_accel +experiment=smoke mode=reflow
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
from orbax.checkpoint import v1 as ocp

from .accel.distillation import distill_step, make_teacher_endpoints
from .accel.reflow import generate_couplings, reflow_step
from .config import Config, register_configs
from .data import ConditionSpec
from .models import DenoiserDiT, build_model
from .tracking import init_tracking
from .train import count_parameters, load_datasets, save_checkpoint
from .training import build_optimizer, update_ema

log = logging.getLogger(__name__)
# Orbax checkpointing logs verbosely via the absl logger; silence INFO-level noise.
logging.getLogger("absl").setLevel(logging.WARNING)

# Config fields the student must share with the teacher to be weight-compatible.
TEACHER_ARCH_FIELDS = ("seq_len", "d_model", "n_blocks", "n_heads", "conv_layers", "cond_dim", "conditional")


def inherit_teacher_config(cfg: Config, teacher_dir: epath.Path) -> None:
    """Copy the teacher's architecture fields from the ``config.yaml`` saved by train.py."""
    path = teacher_dir / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(path)
    teacher_cfg = OmegaConf.create(path.read_text())
    if teacher_cfg.get("mode"):
        raise ValueError("Use a Phase 2 denoiser as teacher")
    if cfg.fm_cfg_weight and cfg.fm_cfg_weight != 1.0:
        if teacher_cfg.get("guidance_space", "velocity") != "velocity" or cfg.guidance_space != "velocity":
            raise ValueError("Guided student training currently uses velocity-space guidance only")
        if not 0 < teacher_cfg.get("cond_drop_prob", 0) < 1:
            raise ValueError("Guided teacher needs both conditional and null training examples")
    for field in TEACHER_ARCH_FIELDS:
        setattr(cfg, field, teacher_cfg[field])


def load_teacher(cfg: Config, cond_spec: ConditionSpec, teacher_dir: epath.Path | None) -> DenoiserDiT:
    """Build the teacher and, if ``teacher_dir`` is given, load its latest EMA weights."""
    teacher = build_model(cfg, cond_spec, nnx.Rngs(cfg.seed))
    if teacher_dir is None:  # smoke: random-init teacher
        return teacher

    abstract = nnx.state(teacher, nnx.Param)
    with ocp.training.Checkpointer(teacher_dir) as ckptr:
        restored = ckptr.load_checkpointables(abstract_checkpointables={"ema_state": abstract})
        step = ckptr.latest.step
    nnx.update(teacher, restored["ema_state"])
    print(f"[accel] loaded teacher EMA (step {step}) from {teacher_dir}")  # type: ignore[union-attr]
    return teacher


def _make_step(mode: str, cfg: Config):
    seq_len, num_steps = cfg.seq_len, cfg.teacher_nfe
    cfg_weight = cfg.fm_cfg_weight or None  # >0 -> accelerate the GUIDED teacher

    if mode == "distill":
        @nnx.jit
        def step(teacher, student, opt, cond, key):
            x0, x1_ids = make_teacher_endpoints(teacher, key, cond, seq_len,
                                                num_steps=num_steps, cfg_weight=cfg_weight)
            return distill_step(student, opt, x0, x1_ids, cond)
        return step

    if mode == "reflow":
        @nnx.jit
        def step(teacher, student, opt, cond, key):
            k_pair, k_t = jax.random.split(key)
            x0, x1 = generate_couplings(teacher, k_pair, cond, seq_len,
                                        num_steps=num_steps, cfg_weight=cfg_weight)
            return reflow_step(student, opt, x0, x1, cond, k_t)
        return step

    raise ValueError(f"unknown mode {mode}")


def run(mode: str, cfg: Config) -> None:
    smoke = cfg.run_name == "smoke"
    teacher_dir = epath.Path(cfg.teacher_dir).resolve() if cfg.teacher_dir else None
    if smoke:
        teacher_dir = None
        cfg.dataset, cfg.conditional = "synthetic", True
        cfg.seq_len, cfg.d_model, cfg.n_blocks, cfg.n_heads = 64, 64, 2, 4
        cfg.batch_size, cfg.accel_steps, cfg.teacher_nfe = 16, 20, 4
    elif teacher_dir is None:
        raise SystemExit("teacher_dir=<run>/checkpoints is required (the dir written by enhancer_flow.train)")
    else:
        inherit_teacher_config(cfg, teacher_dir)
    if not cfg.conditional:
        raise SystemExit("acceleration needs a conditional (CFG-trained) teacher; got conditional=false")

    cfg.total_steps = cfg.accel_steps  # build_optimizer / ckpt step follow the accel stage
    cfg.run_name = f"{cfg.run_name}_{mode}"
    tracker = init_tracking(cfg, smoke=smoke, job_type=f"accel_{mode}")

    splits = load_datasets(cfg)
    # only the train conditions are used (val/test stay untouched for evaluation);
    # the data sequences themselves are never needed — the teacher supplies targets
    train_conds = jnp.asarray(splits.train.conditions, dtype=jnp.float32)
    teacher = load_teacher(cfg, splits.cond_spec, teacher_dir)
    # student starts from the teacher (standard for distillation / reflow)
    student = build_model(cfg, splits.cond_spec, nnx.Rngs(cfg.seed + 1))
    nnx.update(student, jax.tree.map(jnp.copy, nnx.state(teacher, nnx.Param)))

    opt = nnx.Optimizer(student, build_optimizer(cfg), wrt=nnx.Param)
    ema_state = jax.tree.map(jnp.copy, nnx.state(student, nnx.Param))
    step_fn = _make_step(mode, cfg)
    print(f"[accel:{mode}] {count_parameters(student) / 1e6:.2f}M params, L={cfg.seq_len}, "
          f"teacher steps={cfg.teacher_nfe}, cfg_weight={cfg.fm_cfg_weight or None}, "
          f"cond_noise_std={cfg.cond_noise_std}, n_conds={len(train_conds)}")

    key, t0, losses = jax.random.key(cfg.seed), time.time(), []
    for step in range(1, cfg.total_steps + 1):
        # real train conditions + Gaussian jitter: keeps the real (correlated, heavy-tailed)
        # density but spreads into off-diagonal regions the data rarely visits
        key, ki, kn, ks = jax.random.split(key, 4)
        idx = jax.random.randint(ki, (cfg.batch_size,), 0, len(train_conds))
        cond = train_conds[idx] + cfg.cond_noise_std * jax.random.normal(kn, (cfg.batch_size, train_conds.shape[1]))
        loss = step_fn(teacher, student, opt, cond, ks)
        ema_state = update_ema(ema_state, nnx.state(student, nnx.Param), cfg.ema_decay)
        losses.append(float(loss))
        if step % cfg.log_every == 0 or (smoke and step % 5 == 0):
            window = float(np.mean(losses[-cfg.log_every:]))
            print(f"  step {step:>6} | loss {window:.4f}")
            tracker.log({f"train/{mode}_loss": window}, step=step)

    final = float(np.mean(losses[-5:]))
    print(f"[done:{mode}] final loss {final:.4f} in {time.time() - t0:.1f}s")
    tracker.summary({"final_loss": final, "wall_seconds": time.time() - t0})
    tracker.finish()
    if not smoke:
        cfg.extra = {**cfg.extra, "field": "analytic"}
        save_checkpoint(cfg, student, ema_state)
        with open(epath.Path(cfg.ckpt_dir).resolve() / "config.yaml", "w") as f:
            OmegaConf.save(cfg, f, resolve=True)  # same layout as train.py, so a student can be a teacher
    else:
        assert np.isfinite(final) and final < float(np.log(4)) + 0.5
        print(f"[smoke] PASS — {mode} runs end-to-end")


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: Config) -> None:
    print(OmegaConf.to_yaml(cfg))
    print(
        f"[config] {cfg.run_name} | dataset={cfg.dataset} | L={cfg.seq_len} "
        f"| d_model={cfg.d_model} | steps={cfg.accel_steps}"
    )
    mode = cfg.mode
    if mode not in ("distill", "reflow"):
        raise SystemExit(f"mode must be distill|reflow, got {mode!r}")
    run(mode, cfg)


if __name__ == "__main__":
    register_configs()
    main()
