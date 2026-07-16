# Materials Informatics: Predicting Semiconductor Band Gap from Atomic Descriptors

A machine learning pipeline for predicting a material's electronic band gap
from composition-derived physical descriptors — the same type of workflow
used in real materials discovery / high-throughput screening research.

## What this demonstrates

- **Materials informatics workflow**: physical descriptors → feature
  engineering → ML model → property prediction (same structure as pipelines
  built on the Materials Project / AFLOW / OQMD databases)
- Comparing multiple models (Linear Regression vs. Random Forest) and
  interpreting *why* one performs better, not just reporting accuracy
- Feature importance analysis to connect model output back to physical
  understanding — critical for making ML results useful to domain scientists
- Clean, reproducible scikit-learn pipeline

## A note on the data

Real materials property databases (Materials Project, AFLOW) require an
internet connection and API key. To keep this project fully reproducible
offline, the dataset is **synthetic but physically motivated**: band gap is
generated from atomic descriptors using real solid-state trends (e.g., band
gap increasing with electronegativity difference / bond ionicity, per
Pauling's and Phillips' models of semiconductor bonding), plus realistic
noise.

The modeling code is written to be a drop-in replacement: swap
`generate_synthetic_materials_data()` for a Materials Project API query and
the rest of the pipeline (train/test split, model comparison, feature
importance) runs unchanged on real data.

## Results

| Model | MAE (eV) | R² |
|---|---|---|
| Linear Regression | 0.232 | 0.985 |
| Random Forest | 0.285 | 0.976 |

Linear Regression slightly outperforms Random Forest here — because the
underlying physical relationship is close to linear/additive in these
descriptors. This is a useful, honest result: it shows the value of trying
simple models first rather than defaulting to more complex ones.

![Materials ML results](plots/materials_ml_results.png)

*Left: predicted vs. actual band gap (Random Forest). Right: feature
importance — electronegativity difference and ionic character dominate the
prediction, consistent with known semiconductor bonding physics.*

## How to run

```bash
pip install -r requirements.txt
python src/materials_bandgap_prediction.py
```

## Project structure

```
├── src/materials_bandgap_prediction.py
├── data/synthetic_materials_dataset.csv
├── plots/
└── results_summary.txt
```

## Possible extensions

- Replace synthetic data with a real Materials Project API query
  (free API key at materialsproject.org)
- Add crystal structure descriptors (space group, coordination polyhedra)
- Try gradient boosting (XGBoost/LightGBM) and compare
- Use SHAP values instead of built-in feature importance for more rigorous interpretation

## About

Built as part of a portfolio transitioning from experimental condensed
matter / materials physics research into applied data science and
materials informatics roles.
