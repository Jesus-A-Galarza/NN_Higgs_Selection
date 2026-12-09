"""Train on 16 per-event unit-invariant-mass lepton four-vector components.

First run prepare_data_mass_normalized.py beside the original MC/ and data/.
Then run: python train_nn_mass_normalized.py
Packages: numpy pandas matplotlib scikit-learn joblib.
Uses processed/mc_selected.csv; real collision data are excluded from training.

For each event, input p_i = physical p_i / physical m4l, so (sum_i p_i)**2=1.
Leptons are ranked by pT. Only the 16 normalized E/px/py/pz columns enter the
NN: physical m4l, raw momenta, reconstructed Z masses, process, year, charge,
flavor and labels are never inputs. There is no StandardScaler or additional
feature transformation: the actual NN input four-vectors retain unit mass.
Architecture: 16 -> 32 ReLU -> 16 ReLU -> 1 sigmoid.

The output filenames match train_nn.py, including validation_scores.csv,
test_scores.csv and higgs_nn.joblib. Use the saved features list whenever
applying this model. Existing output files with the same names are replaced.
The current plot_score_thresholds.py can read the resulting score tables.

An event's common energy scale is removed. This does NOT guarantee statistical
independence of the classifier and physical mass: dimensionless shape,
boost, lepton-mass and upstream selection information can remain correlated.
Inspect background_mass_check.png and background_mass_efficiency.png.
This remains a baseline classifier, not a significance/yield measurement.
Training classes are balanced by subsampling. Scores, ROC curves and mass
checks use the available MC mixture, without luminosity/cross-section weights.
"""

from copy import deepcopy
from pathlib import Path
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight


# ------------------------- EDIT SETTINGS HERE -------------------------
BASE = Path(__file__).resolve().parent
INPUT = BASE / "processed" / "mc_selected.csv"
OUTPUT = BASE / "nn_results"
SEED = 42
MAX_EPOCHS = 150
PATIENCE = 15
MIN_IMPROVEMENT = 1e-4
MAX_TRAIN_PER_CLASS = 50_000
DIAGNOSTIC_THRESHOLD = 0.5  # Illustration only, not an optimized selection.
MASS_DIAGNOSTIC_BINS = np.linspace(0, 200, 41)  # Physical GeV; plots only.
MASS_EFFICIENCY_THRESHOLDS = (0.2, 0.5, 0.8)
# ----------------------------------------------------------------------

FEATURES = [
    f"{component}_over_m_rank{k}"
    for k in range(1, 5) for component in ("E", "px", "py", "pz")
]


def validate_unit_mass_inputs(df):
    """Check the actual NN features, without depending on stored check columns."""
    values = df[FEATURES].to_numpy(dtype=float).reshape(-1, 4, 4)
    if not np.isfinite(values).all() or not (values[:, :, 0] > 0).all():
        raise ValueError("Normalized four-vector inputs must be finite with positive energies.")
    total = values.astype(np.longdouble).sum(axis=1)
    spatial2 = np.sum(total[:, 1:] ** 2, axis=1)
    mass2 = total[:, 0] ** 2 - spatial2
    tolerance = np.maximum(1e-10, 128 * np.finfo(float).eps
                           * (total[:, 0] ** 2 + spatial2))
    if not np.isfinite(mass2).all() or (np.abs(mass2 - 1) > tolerance).any():
        raise ValueError("NN inputs do not have total invariant square 1. "
                         "Rerun prepare_data_mass_normalized.py; do not use raw inputs.")
    return np.asarray(mass2, dtype=float)


def load_mc():
    if not INPUT.is_file():
        raise FileNotFoundError(
            f"Cannot find {INPUT}. Run prepare_data_mass_normalized.py first "
            "and put train_nn_mass_normalized.py beside it."
        )
    df = pd.read_csv(INPUT)
    metadata = ["label", "sample", "process", "sample_type", "year",
                "channel", "Run", "Event", "source_row", "m4l",
                "input_representation", "normalized_total_m2"]
    missing = sorted(set(FEATURES + metadata) - set(df.columns))
    if missing:
        raise ValueError(f"Prepared CSV is missing columns: {missing}")
    if df.empty:
        raise ValueError("The selected MC table is empty. Inspect cutflow.csv.")
    if df[metadata].isna().any().any():
        raise ValueError("MC metadata contain missing values.")
    if not df["input_representation"].eq("p4_over_m4l_v1").all():
        raise ValueError("Use the output of prepare_data_mass_normalized.py.")
    if not df["label"].isin([0, 1]).all():
        raise ValueError("MC labels must be 0 or 1. Real data must stay separate.")
    if not df["sample_type"].isin(["signal", "background"]).all():
        raise ValueError("Only simulated signal and background are allowed.")
    if not df["label"].eq(df["process"].eq("higgs").astype(int)).all():
        raise ValueError("Labels disagree with the Higgs/background processes.")
    if not df["label"].eq(df["sample_type"].eq("signal").astype(int)).all():
        raise ValueError("Labels disagree with sample_type.")
    df[FEATURES + ["m4l"]] = df[FEATURES + ["m4l"]].apply(
        pd.to_numeric, errors="raise"
    )
    if not np.isfinite(df[FEATURES + ["m4l"]].to_numpy(dtype=float)).all():
        raise ValueError("Network inputs or m4l contain NaN/infinite values.")
    if not df["m4l"].gt(0).all():
        raise ValueError("Physical m4l must be positive for event normalization.")
    mass2 = validate_unit_mass_inputs(df)
    print(f"Normalized total invariant square: {mass2.min():.12g} to {mass2.max():.12g}")
    print("Selected MC events:")
    print(df.groupby(["process", "year", "label"]).size().to_string())
    return df.reset_index(drop=True)


def make_splits(df):
    # Run/Event identifiers are scoped to their source simulation sample.
    groups = (df["sample"].astype(str) + ":" + df["Run"].astype(str)
              + ":" + df["Event"].astype(str))
    y = df["label"].to_numpy(dtype=int)
    group_counts = pd.DataFrame({"label": y, "group": groups}).drop_duplicates()
    counts = group_counts.groupby("label").size().reindex([0, 1], fill_value=0)
    if (counts < 5).any():
        raise ValueError("Need at least five independent events per class to split MC.")

    strata = df["label"].astype(str) + "_" + df["channel"].astype(str)
    counts = pd.DataFrame({"stratum": strata, "group": groups}).drop_duplicates()
    if counts.groupby("stratum").size().min() < 5:
        strata = df["label"].astype(str)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold = np.full(len(df), -1, dtype=int)
    for number, (_, indices) in enumerate(splitter.split(df[FEATURES], strata, groups)):
        fold[indices] = number
    split = np.where(fold == 0, "test", np.where(fold == 1, "validation", "train"))
    # Approximately 60/20/20; all copies of an event remain in the same split.
    if pd.DataFrame({"group": groups, "split": split}).groupby("group")["split"].nunique().max() != 1:
        raise RuntimeError("An event was placed in more than one subset.")
    for name in ("train", "validation", "test"):
        if set(y[split == name]) != {0, 1}:
            raise ValueError(f"{name} lacks signal or background; more MC is needed.")
    return split


def train(df, split):
    rng = np.random.default_rng(SEED)
    y = df["label"].to_numpy(dtype=int)
    pools = [np.flatnonzero((split == "train") & (y == label)) for label in (0, 1)]
    per_class = min(MAX_TRAIN_PER_CLASS, *(len(pool) for pool in pools))
    if per_class < 1 or MAX_EPOCHS < 1 or PATIENCE < 1:
        raise ValueError("Training counts, MAX_EPOCHS and PATIENCE must be positive.")
    indices = np.concatenate([rng.choice(pool, per_class, replace=False) for pool in pools])
    rng.shuffle(indices)
    used = np.zeros(len(df), dtype=bool)
    used[indices] = True

    # These are already unit-mass four-vectors. Do not standardize them again.
    x_train = df.loc[indices, FEATURES]
    x_validation = df.loc[split == "validation", FEATURES]
    y_train, y_validation = y[indices], y[split == "validation"]
    validation_weights = compute_sample_weight("balanced", y_validation)
    model = MLPClassifier(
        hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
        alpha=1e-4, batch_size=min(512, len(indices)),
        learning_rate_init=1e-3, max_iter=1, shuffle=True,
        early_stopping=False, random_state=SEED,
    )
    print(f"\nTraining on {per_class:,} Higgs and {per_class:,} background events.")
    print("Architecture: 16 unit-mass four-vector inputs -> 32 -> 16 -> 1 score")
    history, best_model, best_epoch = [], None, 0
    best_loss, patience_reference, stale = np.inf, np.inf, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        # partial_fit performs one training epoch. Validation never updates weights.
        model.partial_fit(x_train, y_train, classes=np.array([0, 1]))
        train_loss = log_loss(y_train, model.predict_proba(x_train)[:, 1], labels=[0, 1])
        validation_loss = log_loss(
            y_validation, model.predict_proba(x_validation)[:, 1],
            labels=[0, 1], sample_weight=validation_weights,
        )
        if not np.isfinite([train_loss, validation_loss]).all():
            raise RuntimeError("Training produced a non-finite loss.")
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "validation_loss": validation_loss})
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_model = deepcopy(model)
        if validation_loss < patience_reference - MIN_IMPROVEMENT:
            patience_reference, stale = validation_loss, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch:3d}: train loss={train_loss:.4f}, "
                  f"validation loss={validation_loss:.4f}", flush=True)
        if stale >= PATIENCE:
            print(f"Stopping after {PATIENCE} epochs without sufficient improvement.")
            break
    pipeline = Pipeline([("network", best_model)])
    return pipeline, pd.DataFrame(history), used, best_epoch


def save_plots(df, split, scores, history, best_epoch):
    fig, ax = plt.subplots(figsize=(6.5, 4.3), layout="constrained")
    ax.plot(history["epoch"], history["train_loss"], label="Training (balanced)")
    ax.plot(history["epoch"], history["validation_loss"], label="Validation (class balanced)")
    ax.axvline(best_epoch, color="gray", linestyle=":", label=f"Saved epoch {best_epoch}")
    ax.set(xlabel="Training epoch", ylabel="Binary cross-entropy loss")
    ax.legend()
    fig.savefig(OUTPUT / "loss.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5), layout="constrained")
    for name in ("validation", "test"):
        subset = split == name
        truth = df.loc[subset, "label"].to_numpy()
        fpr, tpr, _ = roc_curve(truth, scores[name])
        auc = roc_auc_score(truth, scores[name])
        ax.plot(fpr, tpr, label=f"{name.capitalize()}: AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    ax.set(xlabel="Background efficiency", ylabel="Signal efficiency",
           xlim=(0, 1), ylim=(0, 1.02), title="ROC: available MC mixture")
    ax.legend()
    fig.savefig(OUTPUT / "roc.png", dpi=180)
    plt.close(fig)

    test = df.loc[split == "test"].copy()
    test["nn_score"] = scores["test"]
    fig, ax = plt.subplots(figsize=(6.5, 4.3), layout="constrained")
    for label, name in ((0, "Background"), (1, "Higgs")):
        ax.hist(test.loc[test["label"] == label, "nn_score"],
                bins=np.linspace(0, 1, 31), density=True, histtype="step",
                linewidth=1.7, label=name)
    ax.set(xlabel="NN signal-likeness score", ylabel="Normalized density",
           title="Untouched test simulations", xlim=(0, 1))
    ax.legend()
    fig.savefig(OUTPUT / "scores.png", dpi=180)
    plt.close(fig)

    validation = df.loc[split == "validation"].copy()
    validation["nn_score"] = scores["validation"]
    processes = sorted(validation.loc[validation["label"] == 0, "process"].unique())
    fig, axes = plt.subplots(len(processes), 1, figsize=(7, 3 * len(processes)),
                             squeeze=False, layout="constrained")
    bins = MASS_DIAGNOSTIC_BINS
    for ax, process in zip(axes[:, 0], processes):
        subset = validation.loc[(validation["label"] == 0) & validation["process"].eq(process)]
        for selected, label in ((False, "Before NN selection"), (True, "After NN selection")):
            events = subset.loc[subset["nn_score"] > DIAGNOSTIC_THRESHOLD] if selected else subset
            values, _ = np.histogram(events["m4l"], bins=bins)
            if values.sum():
                ax.stairs(values / (values.sum() * np.diff(bins)), bins,
                          label=f"{label} ({values.sum():,} in view)")
        ax.axvline(125, color="gray", linestyle=":", linewidth=1)
        ax.set(xlabel=r"Four-lepton mass $m_{4\ell}$ [GeV]", ylabel="Normalized density",
               title=f"{process}: diagnostic score > {DIAGNOSTIC_THRESHOLD:g}",
               xlim=(bins[0], bins[-1]))
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=9)
        else:
            ax.text(0.5, 0.5, "No validation events in this mass range",
                    ha="center", va="center", transform=ax.transAxes)
    fig.suptitle("Background mass shapes: unweighted validation MC")
    fig.savefig(OUTPUT / "background_mass_check.png", dpi=180)
    plt.close(fig)
    save_mass_efficiency(validation, processes)


def save_mass_efficiency(validation, processes):
    """Measure residual score-cut dependence on physical mass, on background only."""
    bins = MASS_DIAGNOSTIC_BINS
    centers = (bins[:-1] + bins[1:]) / 2
    panels = ["all_background"] + processes
    ncols = min(2, len(panels))
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.3 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    rows = []
    for ax, process in zip(axes.flat, panels):
        subset = validation.loc[validation["label"].eq(0)]
        if process != "all_background":
            subset = subset.loc[subset["process"].eq(process)]
        denominator, _ = np.histogram(subset["m4l"], bins=bins)
        for threshold in MASS_EFFICIENCY_THRESHOLDS:
            passed = subset.loc[subset["nn_score"] > threshold]
            numerator, _ = np.histogram(passed["m4l"], bins=bins)
            efficiency = np.full(len(denominator), np.nan)
            np.divide(numerator, denominator, out=efficiency, where=denominator > 0)
            ax.plot(centers, efficiency, marker=".", linewidth=1.2,
                    label=f"Score > {threshold:g}")
            for low, high, n, k, eff in zip(bins[:-1], bins[1:], denominator,
                                           numerator, efficiency):
                rows.append({"process": process, "threshold": threshold,
                             "mass_min_GeV": low, "mass_max_GeV": high,
                             "n_before": int(n), "n_after": int(k),
                             "background_efficiency": eff})
        ax.set(title=process.replace("_", " "), xlabel=r"Physical $m_{4\ell}$ [GeV]",
               ylabel="Background fraction retained", xlim=(bins[0], bins[-1]),
               ylim=(0, 1.05))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    fig.suptitle("Residual mass dependence after event normalization", fontsize=14)
    fig.text(0.5, 0.01, "Validation background MC only; sparse bins are noisy. "
             "Unit-mass inputs do not enforce a flat efficiency.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUTPUT / "background_mass_efficiency.png", dpi=180)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUTPUT / "background_mass_efficiency.csv", index=False)


def main():
    df = load_mc()
    split = make_splits(df)
    pipeline, history, used, best_epoch = train(df, split)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    history.to_csv(OUTPUT / "training_history.csv", index=False)
    summary = df[["sample", "process", "year", "label", "channel"]].copy()
    summary["split"], summary["used_for_training"] = split, used
    summary.groupby(list(summary.columns), dropna=False).size().rename("n_events").to_csv(
        OUTPUT / "split_summary.csv"
    )

    scores, metrics = {}, {}
    metadata = ["sample", "process", "year", "channel", "Run", "Event",
                "source_row", "label", "m4l", "input_representation",
                "normalized_total_m2"]
    for name in ("validation", "test"):
        subset = split == name
        scores[name] = pipeline.predict_proba(df.loc[subset, FEATURES])[:, 1]
        truth = df.loc[subset, "label"].to_numpy(dtype=int)
        metrics[name] = {"n_events": int(subset.sum()),
                         "roc_auc_unweighted": float(roc_auc_score(truth, scores[name])),
                         "balanced_log_loss": float(log_loss(
                             truth, scores[name], labels=[0, 1],
                             sample_weight=compute_sample_weight("balanced", truth)))}
        table = df.loc[subset, metadata + FEATURES].copy()
        table["nn_score"] = scores[name]
        table.to_csv(OUTPUT / f"{name}_scores.csv", index=False)
    metrics.update({"best_epoch": best_epoch, "features": FEATURES,
                    "seed": SEED, "sklearn_version": sklearn.__version__,
                    "input_representation": "p4_over_m4l_v1",
                    "input_normalization": "Per-event p_i/m4l in the lab frame; no StandardScaler",
                    "mass_independence": "Absolute common scale removed; residual correlations possible",
                    "normalization": "Unweighted MC; not physical event yields",
                    "threshold": "No optimized threshold has been chosen"})
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump({"pipeline": pipeline, "features": FEATURES, "metrics": metrics},
                OUTPUT / "higgs_nn.joblib")
    save_plots(df, split, scores, history, best_epoch)
    print(f"\nSaved model from epoch {best_epoch}.")
    print(f"Validation AUC: {metrics['validation']['roc_auc_unweighted']:.3f}")
    print(f"Test AUC:       {metrics['test']['roc_auc_unweighted']:.3f}")
    print(f"Results: {OUTPUT}")
    print("Inspect loss.png, scores.png, roc.png, background_mass_check.png,")
    print("and background_mass_efficiency.png for residual mass dependence.")
    print("Threshold optimization needs normalized MC yields and the validation set.")
    print("Review mass sculpting before freezing a selection and applying it to real data.")


if __name__ == "__main__":
    main()
