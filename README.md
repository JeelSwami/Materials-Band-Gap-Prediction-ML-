# Materials Informatics: Predicting Semiconductor Band Gap from Atomic Descriptors

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.3+-f89939)
![pandas](https://img.shields.io/badge/pandas-2.0+-150458)
![NumPy](https://img.shields.io/badge/NumPy-1.24+-013243)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
[![License](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey)](LICENSE)

The band gap decides what a material can do: whether it conducts, insulates,
absorbs sunlight, or emits light. Measuring it takes a synthesized sample;
computing it well takes expensive quantum calculations. So a central question
of materials informatics is: **how far can you get predicting the band gap
from cheap, composition-derived numbers alone?**

This project builds that workflow end to end on a small, fully reproducible
dataset: physical descriptors, feature engineering, model comparison, and
interpretation that connects the model back to the physics. It is the same
structure used in pipelines built on the Materials Project, AFLOW, and OQMD
databases.

## The physics behind the descriptors

Each feature encodes a real solid-state trend, with the sign it has in nature:

- **Electronegativity difference and ionic character.** The more unequal the
  tug-of-war for electrons between the two elements, the more ionic the bond
  and the wider the gap. Ionic character follows Pauling's relation
  `f = 1 - exp(-0.25 (Δχ)²)` [1], and the idea that an ionic contribution
  widens the gap is the heart of Phillips' ionicity theory of semiconductors
  [2]. You can watch it happen across the isoelectronic series
  Ge (0.67 eV), GaAs (1.42 eV), ZnSe (2.7 eV): same electron count,
  increasing ionicity, increasing gap.
- **Average atomic radius.** Bigger atoms have more diffuse orbitals, which
  means wider bands and smaller gaps. That is the story of column IV:
  diamond (5.5 eV), Si (1.1 eV), Ge (0.67 eV), grey Sn (0 eV).
- **Coordination number.** More neighbors means more orbital overlap, wider
  bands, and a smaller gap. Wurtzite ZnO, four-coordinated, has a direct
  3.4 eV gap; squeeze it into the six-coordinated rocksalt structure and the
  gap drops to an indirect 2.7 eV [3]. Push four-coordinated diamond Si into
  six-coordinated beta-tin Si and it turns metallic outright.
- **Atomic size mismatch.** When the two elements are very different in size,
  bonds strain and sites disorder, which nudges the gap down. A weak,
  secondary effect, included as one.

## A note on the data

Real materials databases (Materials Project, AFLOW) need an internet
connection and an API key. To keep this project reproducible offline, the
dataset is **synthetic but physically motivated**: 400 hypothetical binary
compounds whose band gaps are generated from the descriptors above using the
trends above, plus realistic noise. Gaps that close are clipped to zero,
because a compound whose gap closes is simply a metal, and real screening
sets contain metals too.

The modeling code is written to be a drop-in replacement: swap
`generate_synthetic_materials_data()` for a Materials Project API query and
the rest of the pipeline (train/test split, model comparison, interpretation)
runs unchanged on real data.

## Results

| Model | MAE (eV) | R² |
|---|---|---|
| Linear Regression | 0.257 | 0.980 |
| Random Forest | 0.306 | 0.971 |

![Materials ML results](plots/materials_ml_results.png)

*Left: predicted vs. actual band gap for the winning model (Linear
Regression). Right: Random Forest feature importance, dominated by
electronegativity difference and ionic character, consistent with
semiconductor bonding physics.*

Linear regression beats the random forest here, and it should: the generator
combines the descriptors linearly, so linear regression is the correct model
class and the forest can only approximate a plane with steps. On real data
the ranking often flips. Either way, the lesson stands: try the simple model
first, and let the comparison tell you something about the shape of the
problem.

## What the models actually learned

Because the ground truth is known, this project can ask a question real
studies cannot: did the model recover the physics that generated the data?

For the independently sampled descriptors, yes, and cleanly
(see `results_summary.txt` from an actual run):

| Coefficient (eV per unit) | Fitted | True |
|---|---|---|
| avg_atomic_radius | -1.02 | -1.10 |
| size_mismatch | -4.09 | -4.00 |
| coordination_number | -0.115 | -0.150 |

For electronegativity difference and ionic character, no, and that failure
is the most instructive result in the project. Ionic character is a
deterministic function of electronegativity difference, so the two features
are collinear: the fit cannot tell them apart and splits their joint effect
arbitrarily between them (fitted +0.01 and +8.59 against true +2.20 and
+3.00). Predictions are completely unaffected; attribution to individual
collinear features is meaningless. The same effect quietly splits the random
forest importance between those two features in the plot above. Correlated
descriptors are everywhere in real materials feature sets, which is why
methods like permutation importance and SHAP exist, and why importance plots
deserve skepticism.

One more honest artifact: at the metallic end, linear regression happily
predicts negative band gaps, which do not exist. It has no way to know gaps
are bounded below. The standard fix in the literature is to first classify
metal vs. nonmetal, then regress the gap only for nonmetals, which is
exactly how Zhuo, Mansouri Tehrani, and Brgoch structured their
experimental-gap model [4].

## What these numbers do and do not mean

An MAE of 0.26 eV sounds close to state of the art, and that is precisely
why it should not be compared to it. On Matbench's benchmark of roughly
4,600 experimental band gaps, a tuned random forest baseline reaches about
0.45 eV MAE and the best published models sit near 0.29 eV [5]. Those models
fight chemistry in all its messiness; this one solves a clean, low-noise toy
whose answer is linear by construction. The value here is the workflow and
the interpretation, not the leaderboard number.

## Interactive explainer

**Try it live: [jeelswami.github.io/Materials-Band-Gap-Prediction-ML-](https://jeelswami.github.io/Materials-Band-Gap-Prediction-ML-/)**

The scientific story as an interactive page: move the four descriptors and
watch the predicted band gap respond, with real materials marked on the
scale for comparison. Source in [docs/index.html](docs/index.html).

## How to run

```bash
pip install -r requirements.txt
python src/materials_bandgap_prediction.py
```

## Project structure

```
├── src/materials_bandgap_prediction.py
├── data/synthetic_materials_dataset.csv
├── docs/index.html
├── plots/
└── results_summary.txt
```

## Possible extensions

- Replace synthetic data with a real Materials Project API query
  (free API key at materialsproject.org)
- Add a metal/nonmetal classifier ahead of the regressor, as in [4]
- Add crystal structure descriptors (space group, coordination polyhedra)
- Try gradient boosting (XGBoost/LightGBM) and compare
- Use permutation importance or SHAP to handle the collinear descriptors
  honestly

## References

1. L. Pauling, *The Nature of the Chemical Bond*, 3rd ed., Cornell
   University Press (1960). The fractional ionic character relation
   `f = 1 - exp(-0.25 (Δχ)²)`.
2. J. C. Phillips, "Ionicity of the Chemical Bond in Crystals,"
   [*Rev. Mod. Phys.* **42**, 317 (1970)](https://link.aps.org/doi/10.1103/RevModPhys.42.317).
3. A. Segura et al., "Optical properties and electronic structure of
   rock-salt ZnO under pressure,"
   [*Appl. Phys. Lett.* **83**, 278 (2003)](https://doi.org/10.1063/1.1591995).
   Rocksalt ZnO: indirect gap 2.7 ± 0.2 eV.
4. Y. Zhuo, A. Mansouri Tehrani, J. Brgoch, "Predicting the Band Gaps of
   Inorganic Solids by Machine Learning,"
   [*J. Phys. Chem. Lett.* **9**, 1668 (2018)](https://pubs.acs.org/doi/10.1021/acs.jpclett.8b00124).
5. [Matbench `matbench_expt_gap` leaderboard](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_expt_gap/),
   composition-only prediction of experimental band gaps.

## Key technologies

Python, scikit-learn (train/test split, Linear Regression, Random Forest,
feature importances), pandas and NumPy (descriptor generation and the
synthetic dataset), Matplotlib (the results figure).

## About

Built as part of a portfolio transitioning from experimental condensed
matter / materials physics research into applied data science and
materials informatics roles.
