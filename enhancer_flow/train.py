from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import time

import hydra
import jax
import jax.numpy as jnp
import numpy as np
from etils import epath
from flax import nnx
from omegaconf import OmegaConf

from .config import Config, register_configs
from .data import ConditionSpec, EnhancerDataset, make_synthetic
from .models import build_model
from .tracking import init_tracking
from .training import build_optimizer, make_eval_step, make_train_step, update_ema


CHECKPOINTS_TO_KEEP = 1

log = logging.getLogger(__name__)
# Orbax checkpointing logs verbosely via the absl logger; silence INFO-level noise.
logging.getLogger("absl").setLevel(logging.WARNING)



@dataclass(frozen=True)
class DatasetSplits:
    train: EnhancerDataset
    val: EnhancerDataset
    test: EnhancerDataset
    cond_spec: ConditionSpec


@dataclass(frozen=True)
class TrainingResult:
    ema_state: nnx.State
    final_train_loss: float
    wall_seconds: float


def load_datasets(cfg: Config) -> DatasetSplits:
    if cfg.dataset == "synthetic":
        cond_spec = ConditionSpec(dim=cfg.cond_dim, kind="vector")
        return DatasetSplits(
            train=make_synthetic(n=512, seq_len=cfg.seq_len, cond_spec=cond_spec, seed=cfg.seed),
            val=make_synthetic(n=128, seq_len=cfg.seq_len, cond_spec=cond_spec, seed=cfg.seed + 1),
            test=make_synthetic(n=128, seq_len=cfg.seq_len, cond_spec=cond_spec, seed=cfg.seed + 2),
            cond_spec=cond_spec,
        )

    if cfg.dataset == "deepstarr":
        from .data.deepstarr import load_deepstarr

        splits = load_deepstarr(cfg.data_dir)
        return DatasetSplits(
            train=splits["train"],
            val=splits["val"],
            test=splits["test"],
            cond_spec=splits["train"].cond_spec,
        )

    raise ValueError(f"Unknown dataset: {cfg.dataset}")


def batch_to_arrays(batch: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    x1 = batch["x1"].argmax(axis=-1)
    cond = batch["cond"]
    return x1, cond


def count_parameters(model: nnx.Module) -> int:
    params = nnx.state(model, nnx.Param)
    return sum(np.prod(x.shape) for x in jax.tree_util.tree_leaves(params))


def evaluate_dataset(
    model: nnx.Module,
    eval_step: Callable,
    dataset: EnhancerDataset,
    batch_size: int,
    key: jax.Array,
    max_batches: int | None = None,
) -> float:
    losses, weights = [], []

    for batch_id, batch in enumerate(dataset.iter_batches(batch_size, shuffle=False, drop_last=False)):
        if max_batches is not None and batch_id >= max_batches:
            break

        x1, cond = batch_to_arrays(batch)
        loss = eval_step(model, x1, cond, jax.random.fold_in(key, batch_id))
        losses.append(float(loss))
        weights.append(len(x1))
    return float(np.average(losses, weights=weights))


def build_training_state(cfg: Config, cond_spec: ConditionSpec) -> tuple[nnx.Module, nnx.Optimizer, nnx.State]:
    rngs = nnx.Rngs(params=cfg.seed, dropout=cfg.seed + 1)
    model = build_model(cfg, cond_spec, rngs)
    optimizer = nnx.Optimizer(model, build_optimizer(cfg), wrt=nnx.Param)
    ema_state = jax.tree.map(jnp.copy, nnx.state(model, nnx.Param))
    return model, optimizer, ema_state


def run_training(
    cfg: Config,
    model: nnx.Module,
    optimizer: nnx.Optimizer,
    ema_state: nnx.State,
    train_ds: EnhancerDataset,
    val_ds: EnhancerDataset,
    tracker,
    train_key: jax.Array,
    val_key: jax.Array,
) -> TrainingResult:
    train_step = make_train_step(cfg)
    eval_step = make_eval_step(cfg)

    start_time = time.time()
    losses: list[float] = []
    step = 0

    while step < cfg.total_steps:
        for batch in train_ds.iter_batches(cfg.batch_size, shuffle=True, seed=cfg.seed + step):
            train_key, step_key = jax.random.split(train_key)
            x1, cond = batch_to_arrays(batch)

            loss = train_step(model, optimizer, x1, cond, step_key)
            ema_state = update_ema(ema_state, nnx.state(model, nnx.Param), cfg.ema_decay)
            losses.append(float(loss))

            step += 1
            log_progress(cfg, step, losses, start_time, tracker)
            log_validation(cfg, step, model, val_ds, eval_step, val_key, tracker)

            if step >= cfg.total_steps:
                break

    final_train_loss = float(np.mean(losses[-cfg.log_every:]))
    return TrainingResult(
        ema_state=ema_state,
        final_train_loss=final_train_loss,
        wall_seconds=time.time() - start_time,
    )


def log_progress(cfg: Config, step: int, losses: list[float], start_time: float, tracker) -> None:
    if step % cfg.log_every != 0:
        return

    wall_seconds = time.time() - start_time
    loss = float(np.mean(losses[-cfg.log_every:]))
    throughput = step / wall_seconds

    print(f"  step {step:>6} | loss {loss:.4f} | {throughput:.1f} it/s")
    tracker.log({"train/loss": loss, "throughput/it_per_s": throughput}, step=step)


def log_validation(
    cfg: Config,
    step: int,
    model: nnx.Module,
    val_ds: EnhancerDataset,
    eval_step: Callable,
    val_key: jax.Array,
    tracker,
) -> None:
    if step % cfg.eval_every != 0:
        return

    val_loss = evaluate_dataset(model, eval_step, val_ds, cfg.batch_size, val_key)
    print(f"[eval] step {step:>6} | val loss {val_loss:.4f}")
    tracker.log({"val/loss": val_loss}, step=step)


def validate_smoke_run(cfg: Config, final_train_loss: float) -> bool:
    if cfg.run_name != "smoke":
        return False

    baseline = float(np.log(4))
    assert final_train_loss < baseline, f"smoke loss {final_train_loss} did not beat baseline {baseline}"
    print(f"[smoke] PASS - loss {final_train_loss:.4f} < uniform baseline {baseline:.4f}")
    return True


def save_checkpoint(cfg: Config, model: nnx.Module, ema_state: nnx.State) -> None:
    from orbax.checkpoint import v1 as ocp

    ckpt_dir = epath.Path(cfg.ckpt_dir).resolve()
    preservation_policy = ocp.training.preservation_policies.LatestN(n=CHECKPOINTS_TO_KEEP)

    with ocp.training.Checkpointer(ckpt_dir, preservation_policy=preservation_policy) as checkpointer: # type: ignore[arg-type]
        checkpointer.save_checkpointables(
            cfg.total_steps,
            {
                "state": nnx.state(model, nnx.Param),
                "ema_state": ema_state,
            },
            overwrite=True,
        )

    print(f"[ckpt] saved to {ckpt_dir} | ema decay={cfg.ema_decay:.4f}")


@hydra.main(config_path="../conf", config_name="config", version_base=None)
def main(cfg: Config) -> None:
    print(OmegaConf.to_yaml(cfg))
    print(
        f"[config] {cfg.run_name} | dataset={cfg.dataset} | L={cfg.seq_len} "
        f"| d_model={cfg.d_model} | steps={cfg.total_steps}"
    )

    tracker = init_tracking(cfg, job_type="train")
    datasets = load_datasets(cfg)
    model, optimizer, ema_state = build_training_state(cfg, datasets.cond_spec)

    n_params = count_parameters(model)
    print(f"[model] {n_params / 1e6:.2f}M params")
    tracker.summary({"model/params_millions": n_params / 1e6})

    train_key, val_key, test_key = jax.random.split(jax.random.key(cfg.seed), 3)
    result = run_training(
        cfg=cfg,
        model=model,
        optimizer=optimizer,
        ema_state=ema_state,
        train_ds=datasets.train,
        val_ds=datasets.val,
        tracker=tracker,
        train_key=train_key,
        val_key=val_key,
    )

    print(f"[done] final train loss {result.final_train_loss:.4f} in {result.wall_seconds:.1f}s")

    eval_step = make_eval_step(cfg)
    ema_model = build_model(cfg, datasets.cond_spec, nnx.Rngs(cfg.seed))
    nnx.update(ema_model, result.ema_state)
    test_loss = evaluate_dataset(ema_model, eval_step, datasets.test, cfg.batch_size, test_key)
    print(f"[done] test loss {test_loss:.4f}")
    tracker.summary(
        {
            "final_train_loss": result.final_train_loss,
            "final_test_loss": test_loss,
            "wall_seconds": result.wall_seconds,
        }
    )

    if not validate_smoke_run(cfg, result.final_train_loss):
        save_checkpoint(cfg, model, result.ema_state)
        with open(epath.Path(cfg.ckpt_dir).resolve() / "config.yaml", "w") as f:
            OmegaConf.save(cfg, f, resolve=True)  # save config as well


    tracker.finish()


if __name__ == "__main__":
    register_configs()
    main()  # type: ignore