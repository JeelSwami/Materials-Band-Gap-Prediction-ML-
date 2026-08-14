"""
Materials Informatics: Predicting Semiconductor Band Gap from Atomic Descriptors
--------------------------------------------------------------------------------
A compact materials-discovery workflow: predict a compound's electronic band
gap from composition-derived descriptors, compare a simple model against a
flexible one, and connect what the models learn back to solid-state physics.

NOTE ON DATA: Real materials databases (Materials Project, AFLOW, OQMD)
require internet access and an API key. To keep this project reproducible
offline, the dataset is SYNTHETIC but built from real solid-state trends:

  - Band gap grows with electronegativity difference between the two
    elements. Ionic character follows Pauling's relation
    f_ionic = 1 - exp(-0.25 * dChi^2) (Pauling, The Nature of the Chemical
    Bond), and the gap's ionic contribution echoes Phillips' ionicity theory
    (Phillips, Rev. Mod. Phys. 42, 317 (1970)).
  - Band gap shrinks with average atomic radius: larger atoms have more
    diffuse orbitals, wider bands, smaller gaps (the C -> Si -> Ge -> Sn
    series is the textbook example).
  - Band gap shrinks with coordination number: more neighbors means more
    orbital overlap and wider bands. Wurtzite ZnO (4-coordinated, direct
    3.4 eV gap) becomes indirect with a 2.7 eV gap in the 6-coordinated
    rocksalt phase (Segura et al., Appl. Phys. Lett. 83, 278 (2003)), and
    4-coordinated diamond Si turns metallic in 6-coordinated beta-tin Si.
  - Atomic size mismatch between the two elements adds bond strain and
    disorder, a weak secondary effect that nudges the gap down.

Because the generator is linear in these descriptors (plus noise), the
project also demonstrates an underrated lesson: when the data-generating
process is linear, linear regression is the RIGHT model class and beats a
random forest. Try simple models first.

To run on REAL data instead: swap generate_synthetic_materials_data() for a
Materials Project API query (materialsproject.org, free API key); the rest
of the pipeline runs unchanged.

Author: Jeel Swami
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

# Ground-truth coefficients of the data generator, kept in one place so the
# summary can compare what linear regression recovers against what was put in.
# The coordination term is written on the raw CN feature: -0.15*(CN - 6)
# expands to -0.15*CN with +0.9 absorbed into the intercept.
GROUND_TRUTH_COEFS = {
    "electronegativity_diff": 2.2,
    "avg_atomic_radius": -1.1,
    "size_mismatch": -4.0,
    "coordination_number": -0.15,
    "ionic_character": 3.0,
}
GROUND_TRUTH_INTERCEPT = 1.0 + 0.9


def generate_synthetic_materials_data(n=N_SAMPLES):
    """
    Generate a physically motivated synthetic dataset of binary compounds.

    Descriptors:
      electronegativity_diff  Pauling electronegativity difference dChi
      avg_atomic_radius       mean atomic radius of the two elements (Angstrom)
      size_mismatch           fractional atomic size mismatch |rA-rB|/(rA+rB),
                              a proxy for bond strain and site disorder
      coordination_number     4 (zincblende/wurtzite), 6 (rocksalt), 8 (CsCl)
      ionic_character         Pauling's 1 - exp(-0.25*dChi^2)

    The target combines these with signs taken from known trends (see module
    docstring), plus Gaussian noise. Gaps are clipped at zero: a compound
    whose gap closes is a metal, so the dataset contains metals too.
    """
    electronegativity_diff = RNG.uniform(0.1, 2.5, n)
    avg_atomic_radius = RNG.uniform(0.6, 2.2, n)          # Angstrom
    size_mismatch = RNG.uniform(0.0, 0.15, n)             # fractional
    coordination_number = RNG.choice([4, 6, 8], size=n)
    ionic_character = 1 - np.exp(-0.25 * electronegativity_diff**2)  # Pauling

    band_gap = (
        GROUND_TRUTH_COEFS["electronegativity_diff"] * electronegativity_diff
        + GROUND_TRUTH_COEFS["avg_atomic_radius"] * avg_atomic_radius
        + GROUND_TRUTH_COEFS["ionic_character"] * ionic_character
        + GROUND_TRUTH_COEFS["size_mismatch"] * size_mismatch
        - 0.15 * (coordination_number - 6)
        + 1.0
    )
    band_gap += RNG.normal(0, 0.25, n)     # measurement/model noise
    band_gap = np.clip(band_gap, 0, None)  # gap closed -> metal

    return pd.DataFrame({
        "electronegativity_diff": electronegativity_diff,
        "avg_atomic_radius": avg_atomic_radius,
        "size_mismatch": size_mismatch,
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

    # Predicted vs actual for the winning model (Linear Regression)
    lr = results["Linear Regression"]
    axes[0].scatter(lr["y_test"], lr["preds"], alpha=0.6, color="darkred")
    lims = [0, max(lr["y_test"].max(), lr["preds"].max()) + 0.3]
    axes[0].plot(lims, lims, "k--", label="Perfect prediction")
    axes[0].set_xlabel("Actual Band Gap (eV)")
    axes[0].set_ylabel("Predicted Band Gap (eV)")
    axes[0].set_title(f"Linear Regression: R²={lr['r2']:.3f}, MAE={lr['mae']:.3f} eV")
    axes[0].legend()

    # Random forest feature importance (impurity-based; note in README that
    # collinear features like dChi and ionic character split importance)
    rf = results["Random Forest"]
    importances = rf["model"].feature_importances_
    order = np.argsort(importances)
    axes[1].barh(np.array(feature_names)[order], importances[order], color="steelblue")
    axes[1].set_xlabel("Feature Importance (Random Forest)")
    axes[1].set_title("What drives the band gap prediction?")

    plt.tight_layout()
    plt.savefig("plots/materials_ml_results.png", dpi=150)
    plt.close()
    print("Plot saved to plots/materials_ml_results.png")


def write_summary(results, feature_names):
    lr_model = results["Linear Regression"]["model"]
    with open("results_summary.txt", "w") as f:
        f.write("Materials Band Gap Prediction - Model Comparison\n")
        f.write("===================================================\n")
        for name, r in results.items():
            f.write(f"{name}: MAE={r['mae']:.3f} eV, R2={r['r2']:.3f}\n")

        coefs = dict(zip(feature_names, lr_model.coef_))
        f.write("\nPhysics recovery: linear regression coefficients vs. the\n")
        f.write("generator's ground truth, for the independently sampled\n")
        f.write("descriptors (deviations come from noise and from clipping\n")
        f.write("closed gaps to zero for metals):\n")
        for feat in ["avg_atomic_radius", "size_mismatch", "coordination_number"]:
            f.write(f"  {feat:24s} fitted {coefs[feat]:+.3f}"
                    f"   true {GROUND_TRUTH_COEFS[feat]:+.3f}\n")

        f.write("\nCollinearity lesson: ionic_character is a deterministic\n")
        f.write("function of electronegativity_diff, so their individual\n")
        f.write("coefficients are not identifiable. The fit splits their joint\n")
        f.write("effect arbitrarily between them (and the intercept):\n")
        for feat in ["electronegativity_diff", "ionic_character"]:
            f.write(f"  {feat:24s} fitted {coefs[feat]:+.3f}"
                    f"   true {GROUND_TRUTH_COEFS[feat]:+.3f}\n")
        f.write(f"  {'intercept':24s} fitted {lr_model.intercept_:+.3f}"
                f"   true {GROUND_TRUTH_INTERCEPT:+.3f}\n")
        f.write("Predictions are unaffected; attribution to individual\n")
        f.write("collinear features is meaningless. The same effect splits the\n")
        f.write("random forest importance between these two features below.\n")

        f.write("\nTop features driving predictions (Random Forest importance):\n")
        rf_importances = sorted(
            zip(feature_names, results["Random Forest"]["model"].feature_importances_),
            key=lambda x: -x[1]
        )
        for feat, imp in rf_importances:
            f.write(f"  {feat}: {imp:.3f}\n")


def main():
    df = generate_synthetic_materials_data()
    df.to_csv("data/synthetic_materials_dataset.csv", index=False)

    results, feature_names = train_models(df)
    plot_results(results, feature_names)
    write_summary(results, feature_names)


if __name__ == "__main__":
    main()
