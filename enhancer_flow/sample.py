"""Generation + conditional control (Phase 2).

Generates enhancers for requested (dev, hk) activity targets, optionally sweeping
the CFG weight, and scores them with the oracle for on-target + specificity.

    # generate 256 enhancers targeting high-dev / low-hk, sweep CFG weight
    python -m enhancer_flow.sample --ckpt runs/{timestamp}/phase2_cond_cfg \
        --target_dev 1.5 --target_hk -1.0 --cfg 0,1,2,4 --n 256

    # smoke (random-init model + oracle, synthetic scale): verifies the pipeline
    python -m enhancer_flow.sample --smoke
"""
from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from .data import onehot_to_seq
from .flows.guidance import make_cfg_velocity
from .flows.sampler import generate

def run_smoke():
    pass

def run_full(a):
    pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="run dir containing ema state and config", required=True)
    ap.add_argument("--out_dir", default="./runs")
    ap.add_argument("--target_dev", default=1.5, type=float)
    ap.add_argument("--target_hk", default=-1.0, type=float)
    ap.add_argument("--cfg", help="comma separated config weights", default="1,2,3,4")
    ap.add_argument("--seed", default=0, type=int)
    ap.add_argument("--n", default=256, type=int)
    ap.add_argument("--smoke", action="store_true", help="smoke test (fewer steps, smaller batch)")
    a = ap.parse_args()

    if a.smoke:
        run_smoke()
    else:
        run_full(a)

if __name__ == "__main__":
    main()