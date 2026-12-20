
from dataclasses import  dataclass, field
from datetime import datetime

from omegaconf import OmegaConf

# Frozen at import so every ${run_time:} in a config resolves to the same value
# for the whole process (Hydra's built-in ${now:} is only registered inside
# hydra.main, which would break plain OmegaConf loads and tests).
_RUN_TIMESTAMP = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
OmegaConf.register_new_resolver("run_time", lambda: _RUN_TIMESTAMP, replace=True)


@dataclass
class Config:
    # --- run / io ---
    run_name: str = "default"
    cur_time: str = "${run_time:}"
    out_dir: str = "runs/${cur_time}"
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
    total_steps: int = 10_000
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    ema_decay: float = 0.999

    # --- cfg (Phase 2) ---
    cond_drop_prob: float = 0.15        # null-token dropout rate for CFG
    guidance_space: str = "velocity"          # "velocity" | "logits"


    # --- Phase 3/4: baselines + acceleration ---
    # `mode` is the per-script selector: train_baseline -> ar|diffusion|dfm;
    # train_accel -> distill|reflow; train_flowmap -> lmm|consistency|endpoint|bootstrap.
    mode: str = ""
    teacher_dir: str = ""               # run dir of a trained teacher (accel/flowmap)
    teacher_nfe: int = 100              # teacher ODE steps when distilling
    accel_steps: int = 20_000           # steps for the acceleration/flow-map stage
    cond_noise_std: float = 0.5         # Gaussian jitter on the real train conditions fed to the teacher
    # Phase 4 flow-map specifics:
    fm_parametrization: str = "endpoint"  # "velocity" (Boffi) | "endpoint" (Roos 2026)
    fm_cfg_weight: float = 0.0          # >0: distill a GUIDED teacher (controllability); 0=plain

    # --- logging / ckpt ---
    # ckpt_every: int = 5000
    log_every: int = 100
    eval_every: int = 1000
    # TODO: add early stopping
    early_stop_min_delta: float = 0.0
    early_stop_patience: int = 10
    restore_best: bool = True
    run_dir: str = "${out_dir}/${run_name}"
    ckpt_dir: str = "${run_dir}/checkpoints"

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
