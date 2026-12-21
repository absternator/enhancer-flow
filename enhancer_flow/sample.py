"""Phase 2 CFG sweep. Score each weight on the same targets and sampling keys."""

import argparse
from pathlib import Path

from .eval.frontier import main as frontier_main


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, help="Phase 2 run or checkpoint directory")
    ap.add_argument("--out_dir", type=Path, default=Path("runs"))
    ap.add_argument("--cfg", default="1,2,3,4")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--smoke", action="store_true")
    args, extra = ap.parse_known_args()
    if args.smoke:
        frontier_main(["--smoke", "--out", str(args.out_dir / "sample_smoke.json")])
        return
    if args.ckpt is None:
        ap.error("provide --ckpt or --smoke")
    root = args.ckpt
    if (root / "checkpoints").is_dir():
        root = root / "checkpoints"
    frontier_main(["--ckpt", str(root), "--nfe", str(args.steps), "--cfg_sweep", args.cfg,
                   "--n", str(args.n), "--seeds", "0", "--out", str(args.out_dir / "cfg_sweep.json"),
                   *extra])


if __name__ == "__main__":
    main()
