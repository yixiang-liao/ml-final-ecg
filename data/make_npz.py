"""Pack the two Kaggle CSVs into data/mitbih.npz, the copy that is kept in the repository.

The CSVs are 412 MB and 103 MB as text, too large for a plain git repository. Every value in them is
exactly representable as float32, so the arrays are stored as float32 and compressed. The script checks
that reading the file back gives the same numbers as the CSVs and stops if it does not.

Usage (from the repository root; the CSVs are looked for in data/ and then in the parent folder):
    .venv/Scripts/python.exe data/make_npz.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE if (HERE / "mitbih_train.csv").exists() else HERE.parents[1]
OUT = HERE / "mitbih.npz"

arrays = {}
for split in ("train", "test"):
    a64 = pd.read_csv(SRC / f"mitbih_{split}.csv", header=None).to_numpy(np.float64)
    a32 = a64.astype(np.float32)
    if not np.array_equal(a32.astype(np.float64), a64):
        raise SystemExit(f"{split}: float32 does not reproduce the CSV values; not written")
    arrays[split] = a32
    print(f"{split}: {a32.shape}, labels {sorted(np.unique(a32[:, -1]).astype(int).tolist())}")

np.savez_compressed(OUT, **arrays)

with np.load(OUT) as z:                        # read back what was written
    for split, a32 in arrays.items():
        if not np.array_equal(z[split], a32):
            raise SystemExit(f"{split}: the written file does not read back identically")
print(f"written: {OUT}  ({OUT.stat().st_size / 2**20:.1f} MiB)")
