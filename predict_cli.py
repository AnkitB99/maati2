"""
predict_cli.py - command-line version (works without Streamlit).

Example:
    python predict_cli.py --ph 6.8 --moisture 28 --n 420 --p 22 --k 210
    python predict_cli.py --sample "Acidic, nutrient-poor"
"""

import argparse
import sys

import soil_core as sc
from predictor import load_model, predict


def main():
    ap = argparse.ArgumentParser(description="AI Soil Health Monitoring System (CLI)")
    ap.add_argument("--ph", type=float)
    ap.add_argument("--moisture", type=float)
    ap.add_argument("--n", type=float)
    ap.add_argument("--p", type=float)
    ap.add_argument("--k", type=float)
    ap.add_argument("--sample", choices=list(sc.SAMPLE_RECORDS), help="use a built-in sample record")
    a = ap.parse_args()

    if a.sample:
        rec = dict(sc.SAMPLE_RECORDS[a.sample])
    else:
        rec = {"pH": a.ph, "moisture": a.moisture, "N": a.n, "P": a.p, "K": a.k}

    clean, errors, warnings = sc.validate_input(rec)
    if errors:
        print("Input rejected:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    for w in warnings:
        print("Warning:", w)

    category, probs = predict(load_model(), clean)
    print(sc.build_report(clean, category, probs))


if __name__ == "__main__":
    main()
