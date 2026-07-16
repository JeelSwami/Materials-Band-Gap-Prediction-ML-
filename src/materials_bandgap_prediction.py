"""
Materials Informatics: Predicting Semiconductor Band Gap from Atomic Descriptors
------------------------------------------------------------------------------------
This project builds a machine learning pipeline in the style of real materials
discovery workflows: predicting a material's electronic band gap from
composition-derived atomic descriptors (electronegativity difference, atomic
radius mismatch, ionicity, etc.)

NOTE ON DATA: Real materials databases (Materials Project, AFLOW, OQMD) require
internet access to query. To keep this project fully reproducible offline, the
dataset here is SYNTHETIC but physically motivated: features are combined using
real solid-state physics relationships (e.g., band gap increasing with
electronegativity difference, as in Pauling's / Phillips' ionicity models),
plus realistic noise. The modeling pipeline (feature engineering, train/test
split, model comparison, feature importance) is identical to what you'd run
on real Materials Project data - only the data source differs.

To run this on REAL data instead: swap `generate_synthetic_materials_data()`
for a query to the Materials Project API (materialsproject.org, free API key).

Author: [Your Name]
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

RNG = np.random.default_rng(seed=7)
N_SAMPLES = 400


def generate_synthetic_materials_data(n=N_SAMPLES):
    """
    Generate a physically-motivated synthetic dataset of binary compound
    'materials', loosely inspired by real trends in semiconductor physics:

    - Band gap tends to increase with electronegativity difference
      between the two constituent elements (more ionic bonding -> larger gap)
    - Band gap tends to decrease with average atomic radius
      (larger atoms -> more diffuse orbitals -> smaller gap, roughly)
    - Lattice mismatch and coordination number add secondary effects
    """
    electronegativity_diff = RNG.uniform(0.1, 2.5, n)
    avg_atomic_radius = RNG.uniform(0.6, 2.2, n)          # Angstrom
    lattice_mismatch = RNG.uniform(0.0, 0.15, n)          # fractional
    coordination_number = RNG.choice([4, 6, 8], size=n)
    ionic_character = 1 - np.exp(-0.25 * electronegativity_diff**2)  # Pauling-like

    band_gap = (
        2.2 * electronegativity_diff
        - 1.1 * avg_atomic_radius
        + 3.0 * ionic_character
        - 4.0 * lattice_mismatch
        + 0.15 * (coordination_number - 6)
        + 1.0
    )
    band_gap += RNG.normal(0, 0.25, n)     # measurement/model noise
    band_gap = np.clip(band_gap, 0, None)  # band gap can't be negative

    return pd.DataFrame({
        "electronegativity_diff": electronegativity_diff,
        "avg_atomic_radius": avg_atomic_radius,
        "lattice_mismatch": lattice_mismatch,
        "coordination_number": coordination_number,
        "ionic_character": ionic_character,
        "band_gap_eV": band_gap,
    })


def train_models(df):
    X = df.drop(columns=["band_gap_eV"])
    y = df["band_gap_eV"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=7
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=7),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        results[name] = {"model": model, "mae": mae, "r2": r2,
                          "y_test": y_test, "preds": preds}
        print(f"{name:20s}  MAE={mae:.3f} eV   R2={r2:.3f}")

    return results, X.columns


def plot_results(results, feature_names):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Predicted vs actual for best model (Random Forest)
    rf = results["Random Forest"]
    axes[0].scatter(rf["y_test"], rf["preds"], alpha=0.6, color="darkred")
    lims = [0, max(rf["y_test"].max(), rf["preds"].max()) + 0.3]
    axes[0].plot(lims, lims, "k--", label="Perfect prediction")
    axes[0].set_xlabel("Actual Band Gap (eV)")
    axes[0].set_ylabel("Predicted Band Gap (eV)")
    axes[0].set_title(f"Random Forest: R²={rf['r2']:.3f}, MAE={rf['mae']:.3f} eV")
    axes[0].legend()

    # Feature importance
    importances = rf["model"].feature_importances_
    order = np.argsort(importances)
    axes[1].barh(np.array(feature_names)[order], importances[order], color="steelblue")
    axes[1].set_xlabel("Feature Importance")
    axes[1].set_title("What drives the band gap prediction?")

    plt.tight_layout()
    plt.savefig("plots/materials_ml_results.png", dpi=150)
    plt.close()
    print("Plot saved to plots/materials_ml_results.png")


def main():
    df = generate_synthetic_materials_data()
    df.to_csv("data/synthetic_materials_dataset.csv", index=False)

    results, feature_names = train_models(df)
    plot_results(results, feature_names)

    with open("results_summary.txt", "w") as f:
        f.write("Materials Band Gap Prediction - Model Comparison\n")
        f.write("===================================================\n")
        for name, r in results.items():
            f.write(f"{name}: MAE={r['mae']:.3f} eV, R2={r['r2']:.3f}\n")
        f.write("\nTop features driving predictions (Random Forest importance):\n")
        rf_importances = sorted(
            zip(feature_names, results["Random Forest"]["model"].feature_importances_),
            key=lambda x: -x[1]
        )
        for feat, imp in rf_importances:
            f.write(f"  {feat}: {imp:.3f}\n")


if __name__ == "__main__":
    main()
