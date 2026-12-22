# FairLens AI

A model evaluation lab for comparing classification outcomes across groups and thresholds.

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## How it works

Upload a CSV with groups, labels and predicted probabilities. Compare accuracy, positive rate, TPR, FPR, demographic parity gap and equalized odds gap. The bundled predictions come from a deterministic synthetic logistic model.

## Data and evaluation

The bundled CSV contains synthetic demonstration data, not personal or production data. Results on it are for illustration only.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Limitations and responsible use

Group disparities are diagnostic, not proof of discrimination or legal compliance. Small samples yield unstable estimates; missing class denominators are shown as undefined. Never use this demo to decide eligibility.

## Repository structure

- `app.py`: interactive Streamlit dashboard
- `model.py`: reusable analytical engine
- `data/sample.csv`: reproducible example data
- `tests/`: automated checks
- `docs/DESIGN.md`: data schema and design notes

Built as an educational AI portfolio project. Review and understand the code before using it in a real application.
