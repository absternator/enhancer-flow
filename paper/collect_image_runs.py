"""Verify and gather per-budget image results after both Slurm arrays finish."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("runs/image_extension")
records = []
missing = []
for model, count in [("mlp", 10), ("fashion", 5), ("cifar", 5)]:
    for seed in range(41, 41 + count):
        folder = root / f"{model}_{seed}"
        for steps in (1, 2, 4, 8, 16, 32, 64):
            path = folder / f"{steps}.json"
            if not path.exists():
                missing.append(str(path))
                continue
            row = json.loads(path.read_text())
            assert row["steps"] == steps
            assert np.isfinite(list(row.values())).all()
            np.testing.assert_allclose(row["S"] - row["E"], row["G"], atol=1e-10)
            with np.load(folder / f"rows_{steps}.npz") as data:
                for k in ("image_energy", "block_energy", "image_point", "block_point", "spread"):
                    assert data[k].shape == (10000,)
                    np.testing.assert_allclose(row[k], data[k].mean())
            records.append(dict(model=model, seed=seed, **row))
print(len(records), "of 140 budget records verified")
if missing:
    raise SystemExit("Missing:\n" + "\n".join(missing))
results = pd.DataFrame(records)
results.to_csv(root / "scores.csv", index=False)
print("Saved", root / "scores.csv")
