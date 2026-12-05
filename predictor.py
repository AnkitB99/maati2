"""
predictor.py - Prediction layer: loads the saved model and classifies one record.
"""

import joblib
import pandas as pd

import soil_core as sc
import train_model as tm


def load_model():
    """Load the saved model; train it first if it does not exist yet."""
    if not tm.MODEL_PATH.exists():
        tm.train()
    return joblib.load(tm.MODEL_PATH)


def predict(bundle: dict, record: dict) -> tuple[str, dict]:
    """Return (category, {class: probability}) for a *validated* record."""
    X = pd.DataFrame([[record[f] for f in bundle["features"]]], columns=bundle["features"])
    model = bundle["model"]
    proba = model.predict_proba(X)[0]
    probs = {c: float(p) for c, p in zip(model.classes_, proba)}
    ordered = {c: probs.get(c, 0.0) for c in sc.CLASSES}
    category = max(ordered, key=ordered.get)
    return category, ordered
