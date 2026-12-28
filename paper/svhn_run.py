"""SVHN inpainting. Run validation and test as separate Slurm arrays."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from flax import serialization
from image_unet import prepare
from image_scores import outcome_scores, reassigned

DIGESTS = {
    "train": "435e94d69a87fde4fd4d7f3dd208dfc32cb6ae8af2240d066de1df7508d083b8",
    "test": "cdce80dfb2a2c4c6160906d0bd7c68ec5a99d7ca4831afa54f09182025b6a75b",
}
STEPS = (1, 2, 4, 8, 16, 32, 64)
SEEDS = range(41, 46)
VISIBLE = np.ones((32, 32), dtype=bool)
VISIBLE[8:24, 8:24] = False


def images(folder, split):
    path = folder / f"{split}_32x32.mat"
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[split]:
        raise ValueError(path)
    x = loadmat(path, variable_names=["X"])["X"].transpose(3, 0, 1, 2)
    assert x.shape == (73257 if split == "train" else 26032, 32, 32, 3)
    return x.astype(np.float32) / 255


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data if isinstance(data, bytes) else json.dumps(data, allow_nan=False, indent=2).encode())
    tmp.replace(path)


def select(records):
    return {
        key: min(records, key=lambda k: (-records[k][key] if key == "gain" else records[k][key], k))
        for key in ["gain", "visible_mae", "point", "energy"]
    }


def score(sample, y, k, phase, out):
    validation = phase == "validation"
    rng = [np.random.default_rng((900 if validation else 1900) + i) for i in range(8)]
    n = len(y)
    if validation:
        visible = np.empty((n, 8, VISIBLE.sum() * 3), np.float32)
    records = []
    for start in range(0, n, 250):
        truth = y[start : start + 250]
        req = truth.copy()
        req[:, ~VISIBLE] = 0.5 - 2 / 3
        z = np.stack([r.standard_normal(truth.shape, dtype=np.float32) for r in rng])
        a = sample(req, z, k)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite samples")
        if start == 0:
            np.savez_compressed(out / f"{phase}_{k}_examples.npz", truth=truth[:32], samples=a[:, :32])
        m = len(truth)
        obs = a[:, :, VISIBLE, :].reshape(8, m, -1)
        if validation:
            visible[start : start + m] = obs.transpose(1, 0, 2)
        mae = np.abs(obs.astype(float) - truth[:, VISIBLE, :].reshape(m, -1)).mean((0, 2))
        x, t = a.astype(float), truth.astype(float)
        point, energy, spread = outcome_scores(x.reshape(8, m, -1), t.reshape(m, -1))
        hp, he, _ = outcome_scores(x[:, :, ~VISIBLE, :].reshape(8, m, -1), t[:, ~VISIBLE, :].reshape(m, -1))
        records.append(np.stack([mae, point, energy, spread, hp, he], axis=1))
    rows = np.concatenate(records)
    fields = ["visible_mae", "point", "energy", "spread", "hidden_point", "hidden_energy"]
    stats = dict(zip(fields, rows.mean(0).tolist(), strict=True))
    if validation:
        # Coordinate chunks avoid a large float64 copy of all eight draws.
        c = y[:, VISIBLE, :].reshape(n, -1).astype(float)
        flat = visible.reshape(8 * n, -1)
        total = 0.0
        for j in range(0, c.shape[1], 64):
            block = c[:, j : j + 64]
            x = np.asfortranarray(flat[:, j : j + 64], dtype=float)
            total += reassigned(x, block) * block.shape[1]
        stats["shuffle"] = total / c.shape[1]
        stats["gain"] = stats["shuffle"] - stats["visible_mae"]
    np.savez_compressed(out / f"{phase}_{k}_rows.npz", **dict(zip(fields, rows.T, strict=True)))
    return stats


def run(root, seed, phase):
    out = root / str(seed)
    out.mkdir(exist_ok=True)
    ckpt = out / "final.msgpack"
    marker = out / f"{phase}.json"
    if marker.exists():
        print("Already complete", marker)
        return
    if phase == "validation":
        x = images(root / "data", "train")
        ids = np.random.default_rng(4917).permutation(len(x))
        np.save(out / "split.npy", ids)
        train, target = x[ids[5000:]], x[ids[:5000]]
        del x
        budgets = STEPS
    else:
        for s in SEEDS:
            locked = json.loads((root / str(s) / "validation.json").read_text())
            assert locked["seed"] == s and len(locked["scores"]) == 7
            if s == seed:
                choices = locked["choices"]
        budgets = sorted(set(choices.values()))
        train, target = None, images(root / "data", "test")
    params, target, sample = prepare(root / "data", "svhn", seed, ckpt, inpaint_data=(train, target))
    if not ckpt.exists():
        save(ckpt, serialization.to_bytes(params))
    records = {}
    for k in budgets:
        path = out / f"{phase}_{k}.json"
        if not path.exists():
            save(path, score(sample, target, k, phase, out))
        records[k] = json.loads(path.read_text())
        print("Completed", phase, seed, k, flush=True)
    if phase == "validation":
        choices = select(records)
    save(marker, dict(seed=seed, phase=phase, n=len(target), scores=records, choices=choices))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("phase", choices=["validation", "test"])
    args = parser.parse_args()
    run(args.root, args.seed, args.phase)
