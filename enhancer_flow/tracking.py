from __future__ import annotations


from omegaconf import OmegaConf
from .config import Config

class NullTracker:
    """No-op tracker used when wandb is disabled, in smoke runs, or not installed."""

    enabled = False

    def log(self, metrics: dict, step: int | None = None) -> None:  # noqa: D401
        pass

    def summary(self, metrics: dict) -> None:
        pass

    def watch(self, *args, **kwargs) -> None:
        pass

    def finish(self) -> None:
        pass

class WandbTracker:
    enabled = True

    def __init__(self, cfg: Config, *, job_type: str | None = None):
        import wandb

        self._wandb = wandb
        self.run = wandb.init(
            project=cfg.wandb_project,
            entity=(cfg.wandb_entity or None),
            name=cfg.run_name,
            group=(cfg.wandb_group or None),
            job_type=job_type,
            tags=(list(cfg.wandb_tags) or None),
            mode=(cfg.wandb_mode or None), # type: ignore
            config=OmegaConf.to_container(OmegaConf.structured(cfg), resolve=True, throw_on_missing=True),  # type: ignore
            settings=wandb.Settings(start_method="thread"),# full config is logged + searchable
        )

    def log(self, metrics: dict, step: int | None = None) -> None:
        self._wandb.log(metrics, step=step)

    def summary(self, metrics: dict) -> None:
        for k,v in metrics.items():
            self.run.summary[k] = v

    def watch(self, *args, **kwargs) -> None:
        self._wandb.watch(*args, **kwargs)

    def finish(self) -> None:
        self._wandb.finish()


def init_tracking(cfg: Config, *, job_type: str | None = None, smoke: bool = False) -> WandbTracker | NullTracker:
    if smoke or not cfg.use_wandb:
        return NullTracker()

    try:
        return WandbTracker(cfg, job_type=job_type)
    except ImportError:
        print("wandb not installed; using NullTracker instead")
    return NullTracker()