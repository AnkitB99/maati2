"""
generate_dataset.py
-------------------
Creates data/soil_data.csv - a SYNTHETIC labelled soil dataset used so the project
runs fully offline.

How it is made (be upfront about this in your viva / report):
  1. pH, moisture, N, P, K are sampled from realistic ranges (a mix of "good",
     "average" and "degraded" regimes so all classes are represented).
  2. A label (Poor / Moderate / Good) is derived from the agronomic scoring rules
     in soil_core.py, with a little Gaussian noise added to the score to mimic
     borderline cases and measurement error.
  3. A few missing values are injected so the cleaning step in train_model.py is
     genuinely exercised.

To use a REAL dataset instead, put a CSV with columns  pH,moisture,N,P,K,label
(label in Poor / Moderate / Good) in data/ and run:
    python train_model.py --data data/your_file.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import soil_core as sc


def generate(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    regime = rng.choice(["good", "average", "poor"], size=n, p=[0.35, 0.35, 0.30])
    rows = []
    for g in regime:
        if g == "good":
            ph = rng.normal(6.8, 0.5)
            moist = rng.normal(30, 7)
            nn, pp, kk = rng.normal(480, 90), rng.normal(24, 6), rng.normal(250, 50)
        elif g == "average":
            ph = rng.normal(6.4, 1.0)
            moist = rng.normal(27, 12)
            nn, pp, kk = rng.normal(320, 100), rng.normal(14, 6), rng.normal(170, 55)
        else:
            ph = rng.normal(6.2, 1.6)
            moist = rng.normal(25, 17)
            nn, pp, kk = rng.normal(190, 90), rng.normal(8, 5), rng.normal(100, 50)
        rows.append([ph, moist, nn, pp, kk])

    df = pd.DataFrame(rows, columns=sc.FEATURES)
    for f in sc.FEATURES:                       # keep inside the accepted ranges
        _, _, lo, hi, _ = sc.FEATURE_INFO[f]
        df[f] = df[f].clip(lo + 0.01, hi - 0.01)

    scores = df.apply(lambda r: sc.rule_score(r.to_dict()), axis=1)
    scores = scores + rng.normal(0, 0.04, size=n)       # borderline noise
    df["label"] = [sc.score_to_class(s) for s in scores]

    df[["pH", "moisture"]] = df[["pH", "moisture"]].round(2)
    df[["N", "P", "K"]] = df[["N", "P", "K"]].round(1)

    # inject ~1% missing values to exercise the cleaning pipeline
    for f in sc.FEATURES:
        idx = rng.choice(n, size=max(1, n // 100), replace=False)
        df.loc[idx, f] = np.nan
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/soil_data.csv")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    d = generate(a.n, a.seed)
    d.to_csv(out, index=False)
    print(f"Wrote {len(d)} rows to {out}")
    print(d["label"].value_counts().to_string())
