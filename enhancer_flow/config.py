
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class Config:
    # --- run / io ---
    run_name: str = "phase1_uncond"
    out_dir: str = "./runs"
    data_dir: str = "./data_cache"
    seed: int = 69

    # --- data ---
    dataset: str = "deepstarr"          # "deepstarr" | "synthetic"
    seq_len: int = 249
    conditional: bool = False           # Phase 1 unconditional; Phase 2 flips this

    # --- model ---
    d_model: int = 256
    n_blocks: int = 8
    n_heads: int = 8
    conv_layers: int = 3
    cond_dim: int = 2

    # --- optim ---
    batch_size: int = 128
    lr: float = 3e-4
    total_steps: int = 50_000
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_decay: float = 0.999

    # --- cfg (Phase 2) ---
    cond_drop_prob: float = 0.15        # null-token dropout rate for CFG

    # --- Phase 3/4: baselines + acceleration ---
    # `mode` is the per-script selector: train_baseline -> ar|diffusion|dfm;
    # train_accel -> distill|reflow; train_flowmap -> lmm|consistency|endpoint|bootstrap.
    mode: str = ""
    teacher_dir: str = ""               # run dir of a trained teacher (accel/flowmap)
    teacher_nfe: int = 100              # teacher ODE steps when distilling
    accel_steps: int = 20_000           # steps for the acceleration/flow-map stage
    # Phase 4 flow-map specifics:
    fm_parametrization: str = "endpoint"  # "velocity" (Boffi) | "endpoint" (Roos 2026)
    fm_cfg_weight: float = 0.0          # >0: distill a GUIDED teacher (controllability); 0=plain

    # --- logging / ckpt ---
    # ckpt_every: int = 5000
    log_every: int = 100
    eval_every: int = 2500
    # TODO: add early stopping
    early_stop_min_delta: float = 0.0
    early_stop_patience: int = 10
    restore_best: bool = True
    ckpt_dir: str = f"{out_dir}/{run_name}/checkpoints"  # where to save checkpoints (default: runs/<run_name>/checkpoints)

    # --- experiment tracking (wandb) ---
    use_wandb: bool = False
    wandb_project: str = "enhancer-flow"
    wandb_entity: str = ""              # "" -> use the wandb default entity
    wandb_mode: str = "online"          # online | offline | disabled
    wandb_group: str = ""               # group related runs (e.g. a sweep)
    wandb_tags: list = field(default_factory=list)

    # --- sampling (eval) ---
    sample_steps: int = 100
    sample_method: str = "euler"        # "euler" | "heun"

    extra: dict = field(default_factory=dict)


def register_configs() -> None:
    from hydra.core.config_store import ConfigStore

    cs = ConfigStore.instance()
    cs.store(name="base_config", node=Config)
