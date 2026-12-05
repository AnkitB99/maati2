"""
soil_core.py
------------
Core (UI-independent) logic of the AI Soil Health Monitoring System:

  * Input layer constants  : feature names, units, accepted ranges
  * Validation layer       : validate_input()
  * Rule layer             : sub-scores / status of each parameter (used both to
                             label the demo dataset and to explain predictions)
  * Recommendation layer   : cautious, rule-based guidance
  * Report layer           : plain-text report builder

Everything here is pure Python so it can be unit-tested without Streamlit.
"""

from __future__ import annotations

import math
from datetime import datetime

FEATURES = ["pH", "moisture", "N", "P", "K"]
CLASSES = ["Poor", "Moderate", "Good"]          # ordered worst -> best

# name -> (label, unit, hard_min, hard_max, default)
FEATURE_INFO = {
    "pH":       ("Soil pH",               "",      3.0,   10.0,   6.5),
    "moisture": ("Soil moisture",         "%",     0.0,  100.0,  30.0),
    "N":        ("Available nitrogen (N)", "kg/ha", 0.0, 1000.0, 300.0),
    "P":        ("Available phosphorus (P)", "kg/ha", 0.0, 150.0, 15.0),
    "K":        ("Available potassium (K)", "kg/ha", 0.0, 800.0, 200.0),
}

# Widely used Indian soil-fertility rating classes (kg/ha) -> (low_below, high_above)
NPK_RATING = {
    "N": (280.0, 560.0),
    "P": (10.0, 25.0),
    "K": (120.0, 280.0),
}
PH_OPTIMAL = (6.0, 7.5)
MOISTURE_OPTIMAL = (20.0, 40.0)

# Weights used by the rule-based score (sum = 1)
WEIGHTS = {"pH": 0.30, "N": 0.20, "P": 0.20, "K": 0.20, "moisture": 0.10}

# Score -> category thresholds
POOR_BELOW = 0.45
GOOD_FROM = 0.75

# Indicative pH tolerance of common crops (general agronomic references; verify locally)
CROP_PH = {
    "Rice": (5.0, 7.0),
    "Wheat": (6.0, 7.5),
    "Maize": (5.8, 7.0),
    "Soybean": (6.0, 7.0),
    "Cotton": (5.8, 8.0),
    "Sugarcane": (6.0, 7.5),
    "Groundnut": (5.9, 7.0),
    "Chickpea": (6.0, 7.5),
    "Potato": (5.0, 6.5),
    "Tomato": (6.0, 6.8),
}

DISCLAIMER = (
    "Indicative, educational output only. It is NOT a substitute for laboratory "
    "soil testing or advice from a local agronomist / agriculture extension office."
)

SAMPLE_RECORDS = {
    "Healthy loam": {"pH": 6.8, "moisture": 28.0, "N": 420.0, "P": 22.0, "K": 210.0},
    "Acidic, nutrient-poor": {"pH": 4.9, "moisture": 14.0, "N": 150.0, "P": 6.0, "K": 70.0},
    "Alkaline, low phosphorus": {"pH": 8.6, "moisture": 24.0, "N": 330.0, "P": 7.0, "K": 190.0},
    "Dry but fertile": {"pH": 7.0, "moisture": 9.0, "N": 520.0, "P": 28.0, "K": 300.0},
    "Waterlogged": {"pH": 6.4, "moisture": 62.0, "N": 260.0, "P": 14.0, "K": 150.0},
}


# --------------------------------------------------------------------------- #
# Validation layer
# --------------------------------------------------------------------------- #
def validate_input(record: dict) -> tuple[dict, list[str], list[str]]:
    """Validate a soil record.

    Returns (clean_record, errors, warnings).
    ``errors`` non-empty  -> record must not be used for prediction.
    ``warnings``          -> record is usable but unusual.
    """
    errors: list[str] = []
    warnings: list[str] = []
    clean: dict[str, float] = {}

    for f in FEATURES:
        label, unit, lo, hi, _ = FEATURE_INFO[f]
        unit_txt = f" {unit}" if unit else ""
        raw = record.get(f)
        if raw is None or (isinstance(raw, str) and raw.strip() == ""):
            errors.append(f"{label} is missing.")
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{label} must be a number (got {raw!r}).")
            continue
        if math.isnan(val) or math.isinf(val):
            errors.append(f"{label} must be a finite number.")
            continue
        if val < lo or val > hi:
            errors.append(f"{label} = {val:g}{unit_txt} is outside the accepted range {lo:g}–{hi:g}{unit_txt}.")
            continue
        clean[f] = val

    if not errors:
        if clean["pH"] < 4.0 or clean["pH"] > 9.5:
            warnings.append("pH is extreme; please re-check the measurement.")
        if clean["moisture"] > 80:
            warnings.append("Moisture above 80% suggests saturated / waterlogged soil.")
        if clean["N"] > 800 or clean["P"] > 80 or clean["K"] > 650:
            warnings.append("A nutrient value is unusually high; confirm the units (kg/ha).")
    return clean, errors, warnings


# --------------------------------------------------------------------------- #
# Rule layer
# --------------------------------------------------------------------------- #
def _trap(x: float, zero_lo: float, full_lo: float, full_hi: float, zero_hi: float) -> float:
    """Trapezoid membership: 0 below zero_lo, ramps to 1 at full_lo, 1 until full_hi, ramps to 0 at zero_hi."""
    if x <= zero_lo or x >= zero_hi:
        return 0.0
    if full_lo <= x <= full_hi:
        return 1.0
    if x < full_lo:
        return (x - zero_lo) / (full_lo - zero_lo)
    return (zero_hi - x) / (zero_hi - full_hi)


def sub_scores(r: dict) -> dict:
    """Per-parameter suitability 0..1."""
    return {
        "pH": _trap(r["pH"], 4.5, PH_OPTIMAL[0], PH_OPTIMAL[1], 9.0),
        "moisture": _trap(r["moisture"], 5.0, MOISTURE_OPTIMAL[0], MOISTURE_OPTIMAL[1], 70.0),
        "N": _trap(r["N"], 100.0, 400.0, 1e9, 2e9),
        "P": _trap(r["P"], 5.0, 20.0, 1e9, 2e9),
        "K": _trap(r["K"], 60.0, 200.0, 1e9, 2e9),
    }


def rule_score(r: dict) -> float:
    """Weighted soil-health score in 0..1 (used to label the demo dataset)."""
    s = sub_scores(r)
    return sum(WEIGHTS[k] * s[k] for k in FEATURES)


def score_to_class(score: float) -> str:
    if score < POOR_BELOW:
        return "Poor"
    if score < GOOD_FROM:
        return "Moderate"
    return "Good"


def parameter_status(r: dict) -> dict:
    """Human-readable status of each parameter: (status, comment)."""
    out = {}
    ph = r["pH"]
    if ph < 5.5:
        out["pH"] = ("Strongly acidic" if ph < 5.0 else "Acidic", "below the usual 6.0–7.5 optimum")
    elif ph < PH_OPTIMAL[0]:
        out["pH"] = ("Slightly acidic", "just under the 6.0–7.5 optimum")
    elif ph <= PH_OPTIMAL[1]:
        out["pH"] = ("Optimal", "within the 6.0–7.5 optimum")
    elif ph <= 8.5:
        out["pH"] = ("Alkaline", "above the 6.0–7.5 optimum")
    else:
        out["pH"] = ("Strongly alkaline", "well above the 6.0–7.5 optimum")

    m = r["moisture"]
    if m < MOISTURE_OPTIMAL[0]:
        out["moisture"] = ("Dry" if m < 10 else "Low", "below the 20–40% comfortable range")
    elif m <= MOISTURE_OPTIMAL[1]:
        out["moisture"] = ("Optimal", "within the 20–40% comfortable range")
    else:
        out["moisture"] = ("Wet" if m <= 60 else "Waterlogged", "above the 20–40% comfortable range")

    for nutrient in ("N", "P", "K"):
        low, high = NPK_RATING[nutrient]
        v = r[nutrient]
        if v < low:
            out[nutrient] = ("Low", f"below {low:g} kg/ha")
        elif v <= high:
            out[nutrient] = ("Medium", f"{low:g}–{high:g} kg/ha")
        else:
            out[nutrient] = ("High", f"above {high:g} kg/ha")
    return out


# --------------------------------------------------------------------------- #
# Recommendation layer
# --------------------------------------------------------------------------- #
def recommendations(r: dict, category: str) -> list[str]:
    """Cautious, general guidance derived from measured values."""
    st = parameter_status(r)
    tips: list[str] = []

    if r["pH"] < PH_OPTIMAL[0]:
        tips.append("pH is on the acidic side. Liming material is commonly used to raise pH, but the "
                    "quantity depends on soil type and buffering - get a lime requirement test first.")
    elif r["pH"] > PH_OPTIMAL[1]:
        tips.append("pH is on the alkaline side. Organic matter (compost / FYM) and, where a lab "
                    "recommends it, gypsum or elemental sulphur are commonly discussed options.")

    if r["moisture"] < MOISTURE_OPTIMAL[0]:
        tips.append("Soil is dry. Consider irrigation scheduling and mulching to conserve moisture.")
    elif r["moisture"] > MOISTURE_OPTIMAL[1]:
        tips.append("Soil is very wet. Check drainage; prolonged waterlogging reduces root oxygen "
                    "and can cause nitrogen loss.")

    names = {"N": "Nitrogen", "P": "Phosphorus", "K": "Potassium"}
    for n in ("N", "P", "K"):
        if st[n][0] == "Low":
            tips.append(f"{names[n]} is low. A balanced fertiliser plan or organic manure may help; "
                        f"follow your local soil-test-based dose rather than a fixed amount.")
        elif st[n][0] == "High":
            tips.append(f"{names[n]} is high. Avoid adding more of this nutrient until a later test shows need.")

    if not tips:
        tips.append("All measured values are in a comfortable range. Maintain with crop rotation, "
                    "organic matter and periodic soil testing.")

    if category == "Poor":
        tips.append("Overall condition is poor: prioritise a full laboratory soil test and consult an agronomist.")
    return tips


def crop_suggestions(r: dict) -> dict:
    """Crops whose typical pH range contains the measured pH (very indicative)."""
    ph = r["pH"]
    suitable = [c for c, (lo, hi) in CROP_PH.items() if lo <= ph <= hi]
    marginal = [c for c, (lo, hi) in CROP_PH.items()
                if c not in suitable and (lo - 0.5) <= ph <= (hi + 0.5)]
    return {"suitable": suitable, "marginal": marginal}


# --------------------------------------------------------------------------- #
# Report layer
# --------------------------------------------------------------------------- #
def build_report(r: dict, category: str, probs: dict | None = None) -> str:
    st = parameter_status(r)
    lines = []
    lines.append("AI SOIL HEALTH MONITORING SYSTEM - SOIL REPORT")
    lines.append("=" * 52)
    lines.append(f"Generated : {datetime.now().strftime('%d-%m-%Y %H:%M')}")
    lines.append("")
    lines.append(f"Predicted soil-health category : {category.upper()}")
    if probs:
        lines.append("Model confidence               : " +
                     ", ".join(f"{c} {p*100:.0f}%" for c, p in probs.items()))
    lines.append("")
    lines.append("Input values")
    lines.append("-" * 52)
    for f in FEATURES:
        label, unit, *_ = FEATURE_INFO[f]
        lines.append(f"{label:<28}{r[f]:>8g} {unit:<7} {st[f][0]}")
    lines.append("")
    lines.append("Guidance")
    lines.append("-" * 52)
    for i, t in enumerate(recommendations(r, category), 1):
        lines.append(f"{i}. {t}")
    cs = crop_suggestions(r)
    lines.append("")
    lines.append("Crops whose usual pH range fits (indicative)")
    lines.append("-" * 52)
    lines.append("Suitable : " + (", ".join(cs["suitable"]) or "none of the listed crops"))
    if cs["marginal"]:
        lines.append("Marginal : " + ", ".join(cs["marginal"]))
    lines.append("")
    lines.append("NOTE: " + DISCLAIMER)
    return "\n".join(lines)
