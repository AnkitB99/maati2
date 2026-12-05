# AI Soil Health Monitoring System

Mini Project (PBL) – Dept. of AIML, Zeal College of Engineering & Research, Pune
Group 1: Sanskruti Mendhe (32), Kunal Shewale (50), Mohan Rathod (47) · Guide: Prof. Vyankatesh Shinde

A software-only web app that takes soil **pH, moisture, N, P, K**, validates them, predicts an
indicative soil-health category (**Poor / Moderate / Good**) with a Random Forest, and shows a
report with guidance, charts and a downloadable text report.

## Run it

```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

The model trains automatically on first launch (a few seconds). To train manually and see the
metrics in the terminal: `python train_model.py`

No Streamlit? Use the command line: `python predict_cli.py --ph 6.8 --moisture 28 --n 420 --p 22 --k 210`

Tests: `python -m unittest discover -s tests -v`

## Project structure

| File | Role (matches your architecture slide) |
|---|---|
| `app.py` | Presentation layer – Streamlit dashboard (Analyse, Model performance, History, About) |
| `soil_core.py` | Input ranges, validation layer, rule/recommendation layer, report builder |
| `predictor.py` | Prediction layer – loads model, returns class + probabilities |
| `train_model.py` | Data + Model + Testing modules – cleaning, baseline vs Random Forest, metrics, confusion matrix |
| `generate_dataset.py` | Builds the demo dataset `data/soil_data.csv` |
| `predict_cli.py` | Command-line interface |
| `tests/test_core.py` | 14 unit tests (validation, rules, model sanity) |
| `model/` | Saved model, `metrics.json`, confusion-matrix and feature-importance plots |

## IMPORTANT – be honest about the dataset

The synopsis says "reliable labelled dataset". No internet access was available when this was built,
so the bundled `data/soil_data.csv` is **synthetic**: values are sampled from realistic ranges and
labelled by the agronomic scoring rules in `soil_core.py` plus noise. Consequences:

* The accuracy figures (about 89 % for Random Forest vs about 79 % for Logistic Regression on the held-out
  test set) demonstrate that the pipeline works. They are **not** real-world field accuracy. The app
  says this on the Model-performance tab.
* To use a real dataset (e.g. from Kaggle or a government soil-health-card dataset), make a CSV with
  columns `pH,moisture,N,P,K,label` (label = Poor/Moderate/Good), then run
  `python train_model.py --data path/to/file.csv`. Delete `model/` first if you want the app to retrain.

## Reference values used by the rules

* pH optimum 6.0–7.5; moisture comfortable 20–40 %
* N: low < 280, medium 280–560, high > 560 kg/ha
* P: low < 10, medium 10–25, high > 25 kg/ha
* K: low < 120, medium 120–280, high > 280 kg/ha
* Crop pH ranges are general approximations – verify against local agronomic guidance before citing.

Guidance is deliberately cautious and non-prescriptive (no fixed fertiliser doses). This is an
educational prototype, not a substitute for laboratory soil testing.
