# Adapted from the supplied mass-normalized preparer.
# The study wrapper supports chunks and preserves event IDs as strings.
"""Build unit-invariant-mass four-vector inputs directly from raw HiggsTo4L CSVs.

Place beside the original MC/ folder and optional data/ folder, then run:
    python prepare_data_mass_normalized.py
    python train_nn_mass_normalized.py
    python plot_score_thresholds.py

Dependencies: numpy, pandas. Energies and momenta are in GeV (c = 1).

For each event, P = sum_i p_i and m4l = sqrt(P.E**2 - |P.p|**2).
All four components of every lepton are divided by THAT EVENT'S m4l:
    p_i_normalized = p_i / m4l
Thus (sum_i p_i_normalized)**2 = 1 with the (+---) metric.
No rest-frame boost is applied: this invariant condition holds in the lab frame.

Leptons are ordered by decreasing pT, an ordering unchanged by a common
positive rescaling. The 16 E/px/py/pz_over_m_rank* columns are the only NN
inputs in train_nn_mass_normalized.py. No StandardScaler is applied there.

The output directory and usual filenames are retained: processed/MC,
processed/data, mc_selected.csv, data_selected.csv, and cutflow.csv. Physical
m4l and original dimensional observables are kept as metadata for plots only.
If data/ is absent, data_selected.csv is written with headers and zero rows;
real collision data are never needed for training.
Z-pair reconstruction determines baseline eligibility: every retained event
must have two disjoint same-flavor, opposite-charge (SFOS) electron/muon pairs.
The chosen pairing is not used to order or construct the normalized NN inputs.
Only the 4e, 4mu and 2e2mu channels can satisfy this requirement. Flavor counts
alone are insufficient: the charges must permit both disjoint pairs.

No paper pT, eta, dilepton-mass or four-lepton-mass thresholds are applied.
Malformed rows, nonpositive four-lepton invariant mass (normalization
undefined), numerically invalid normalized vectors, and rows without two SFOS
pairs are excluded and counted. The same baseline is applied to data and MC.
Existing upstream CSV selections cannot be undone. Removing an overall mass
scale does NOT guarantee statistical independence of score and physical mass.
Use train_nn_mass_normalized.py rather than the original 19-input trainer.
Existing output tables with the same names are replaced; raw CSVs are untouched.
"""

from itertools import combinations
from pathlib import Path
import re

import numpy as np
import pandas as pd


# ------------------------- EDIT SETTINGS HERE -------------------------
BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "processed"
MZ = 91.1876
NORMALIZED_COMPONENTS = ("E", "px", "py", "pz")
NORMALIZED_FEATURES = [
    f"{component}_over_m_rank{k}"
    for k in range(1, 5) for component in NORMALIZED_COMPONENTS
]
# ----------------------------------------------------------------------

PAIRS = list(combinations(range(4), 2))
PAIRINGS = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
LEPTON_COLUMNS = [
    f"{name}{i}"
    for i in range(1, 5)
    for name in ("PID", "Q", "E", "px", "py", "pz", "eta", "phi")
]


def invariant_mass(energy, px, py, pz):
    """Reject negative mass squared, apart from CSV rounding near zero."""
    p2 = px**2 + py**2 + pz**2
    mass2 = energy**2 - p2
    tolerance = 1e-5 * np.maximum(energy**2 + p2, 1.0)
    return np.where(
        mass2 >= -tolerance, np.sqrt(np.maximum(mass2, 0.0)), np.nan
    )


def normalize_four_vectors(energy, px, py, pz):
    """Return physical masses, p_i/m4l, their total squared norm and validity.

    Each input has shape (n_events, 4). The normalized result has shape
    (n_events, 4_leptons, 4_components), in E, px, py, pz order. Accumulation
    in extended precision limits cancellation for boosted events. No small
    positive-mass cutoff, clipping, or replacement by dummy values is used.
    """
    p4 = np.stack((energy, px, py, pz), axis=-1)
    total = p4.astype(np.longdouble).sum(axis=1)
    spatial2 = np.sum(total[:, 1:] ** 2, axis=1)
    mass2 = total[:, 0] ** 2 - spatial2
    valid = (np.isfinite(p4).all(axis=(1, 2))
             & (energy > 0).all(axis=1) & np.isfinite(mass2) & (mass2 > 0))
    mass = np.full(len(p4), np.nan)
    mass[valid] = np.sqrt(mass2[valid]).astype(float)
    normalized = np.full_like(p4, np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        np.divide(p4, mass[:, None, None], out=normalized,
                  where=valid[:, None, None])
    unit_total = normalized.astype(np.longdouble).sum(axis=1)
    norm2 = (unit_total[:, 0] ** 2
             - np.sum(unit_total[:, 1:] ** 2, axis=1)).astype(float)
    # Roundoff allowance scales with the terms that cancel in the invariant.
    scale = (unit_total[:, 0] ** 2
             + np.sum(unit_total[:, 1:] ** 2, axis=1)).astype(float)
    tolerance = np.maximum(1e-10, 128 * np.finfo(float).eps * scale)
    normalized_valid = (valid & np.isfinite(normalized).all(axis=(1, 2))
                        & np.isfinite(norm2) & (np.abs(norm2 - 1) <= tolerance))
    return mass, normalized, norm2, valid, normalized_valid


def sample_info(path, folder):
    match = re.search(r"(2011|2012)$", path.stem)
    if match is None:
        raise ValueError(f"Cannot identify the year in {path.name}")
    year = int(match.group(1))
    prefix = path.stem[:match.start()].rstrip("_").lower()
    if folder == "data":
        return year, "data", "data", -1

    processes = {
        "higgs": "higgs",
        "zzto4e": "zz",
        "zzto4mu": "zz",
        "zzto2mu2e": "zz",
        "dy1050": "dy",
        "dy50": "dy",
        "ttbar": "ttbar",
    }
    if prefix not in processes:
        raise ValueError(f"Unknown MC sample: {path.name}")
    process = processes[prefix]
    label = int(process == "higgs")
    return year, process, "signal" if label else "background", label


def prepare_sample(path, folder, frame=None, row_offset=0):
    year, process, sample_type, label = sample_info(path, folder)
    df = (pd.read_csv(path, encoding="utf-8-sig", dtype={"Run": str, "Event": str})
          if frame is None else frame.copy())
    df.columns = df.columns.str.strip()
    required = ["Run", "Event"] + LEPTON_COLUMNS
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")

    # Keep the original CSV row number for tracking events after selection.
    df["source_row"] = row_offset + np.arange(len(df))
    df[LEPTON_COLUMNS] = df[LEPTON_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )

    def array(name):
        return df[[f"{name}{i}" for i in range(1, 5)]].to_numpy(dtype=float)

    pid, charge = array("PID"), array("Q")
    energy, px, py, pz = (array(name) for name in ("E", "px", "py", "pz"))
    eta, phi = array("eta"), array("phi")
    abs_pid = np.abs(pid)
    pt = np.hypot(px, py)
    n = len(df)

    pair_mass = {}
    sfos = {}
    for i, j in PAIRS:
        pair_mass[i, j] = invariant_mass(
            energy[:, i] + energy[:, j], px[:, i] + px[:, j],
            py[:, i] + py[:, j], pz[:, i] + pz[:, j],
        )
        sfos[i, j] = (
            (abs_pid[:, i] == abs_pid[:, j])
            & (charge[:, i] == -charge[:, j])
        )

    # Reconstruct and order the candidates without any Z mass windows.
    # Each candidate uses two disjoint same-flavor, opposite-charge pairs.
    best_distance = np.full(n, np.inf)
    mz1, mz2 = np.full(n, np.nan), np.full(n, np.nan)
    z_indices = np.full((n, 4), -1, dtype=int)
    for first, second in PAIRINGS:
        m_first, m_second = pair_mass[first], pair_mass[second]
        valid = (
            sfos[first] & sfos[second]
            & np.isfinite(m_first) & np.isfinite(m_second)
        )
        first_is_z1 = np.abs(m_first - MZ) <= np.abs(m_second - MZ)
        candidate_z1 = np.where(first_is_z1, m_first, m_second)
        candidate_z2 = np.where(first_is_z1, m_second, m_first)
        distance = np.abs(candidate_z1 - MZ)
        better = valid & (distance < best_distance)
        best_distance[better] = distance[better]
        mz1[better], mz2[better] = candidate_z1[better], candidate_z2[better]
        indices = np.where(
            first_is_z1[:, None], np.array(first + second),
            np.array(second + first),
        )
        z_indices[better] = indices[better] + 1  # Original lepton numbers 1-4.

    m4l, normalized_p4, normalized_norm2, positive_mass, normalized_valid = (
        normalize_four_vectors(energy, px, py, pz)
    )

    # Validity, normalizability and two-pair baseline: no kinematic thresholds.
    # Counts remain cumulative, with the same cutflow.csv schema as before.
    keep = np.ones(n, dtype=bool)
    cutflow = []

    def record_check(name, condition):
        nonlocal keep
        keep &= condition
        count = int(keep.sum())
        cutflow.append({
            "sample": path.stem, "year": year, "process": process,
            "sample_type": sample_type, "cut": name,
            "n_events": count, "fraction_of_input": count / n if n else 0.0,
        })

    record_check("input", np.ones(n, dtype=bool))
    record_check("valid numeric inputs, event IDs and electron/muon IDs", (
        np.isfinite(df[LEPTON_COLUMNS].to_numpy(dtype=float)).all(axis=1)
        & df[["Run", "Event"]].notna().all(axis=1).to_numpy()
        & np.isin(abs_pid, [11, 13]).all(axis=1)
        & np.isin(charge, [-1, 1]).all(axis=1)
        & (energy > 0).all(axis=1)
        & np.isfinite(pt).all(axis=1)
    ))
    record_check("finite positive m4l (required to divide by m4l)", positive_mass)
    record_check("finite normalized four-vectors with total invariant square 1",
                 normalized_valid)
    record_check("two disjoint same-flavor opposite-charge lepton pairs",
                 np.isfinite(best_distance))

    # Add only selected rows. Original lepton columns retain their ordering.
    selected = df.loc[keep].copy()
    selected["m4l"], selected["mZ1"], selected["mZ2"] = (
        m4l[keep], mz1[keep], mz2[keep]
    )
    for k, name in enumerate(("Z1_l1", "Z1_l2", "Z2_l1", "Z2_l2")):
        selected[name] = z_indices[keep, k]
    for k in range(4):
        selected[f"pt{k + 1}"] = pt[keep, k]

    # Consistent pT-ranked inputs for a later neural network: rank 1 is highest.
    order = np.argsort(-pt[keep], axis=1, kind="stable")
    ranked_p4 = np.take_along_axis(normalized_p4[keep], order[:, :, None], axis=1)
    for k in range(4):
        for component_number, component in enumerate(NORMALIZED_COMPONENTS):
            selected[f"{component}_over_m_rank{k + 1}"] = (
                ranked_p4[:, k, component_number]
            )
    selected["normalized_total_m2"] = normalized_norm2[keep]
    selected["input_representation"] = "p4_over_m4l_v1"
    selected["has_sfos_pairing"] = np.isfinite(best_distance[keep])
    ranked = {}
    for name, values in (("pt", pt), ("eta", eta), ("phi", phi),
                         ("absPID", abs_pid)):
        ranked[name] = np.take_along_axis(values[keep], order, axis=1)
        for k in range(4):
            selected[f"{name}_rank{k + 1}"] = ranked[name][:, k]
    for i, j in PAIRS:
        dphi = (ranked["phi"][:, i] - ranked["phi"][:, j] + np.pi) % (2 * np.pi) - np.pi
        deta = ranked["eta"][:, i] - ranked["eta"][:, j]
        selected[f"dR_rank{i + 1}{j + 1}"] = np.hypot(deta, dphi)

    n_electrons = (abs_pid[keep] == 11).sum(axis=1)
    selected["channel"] = pd.Series(n_electrons).map({
        0: "4mu", 1: "1e3mu", 2: "2e2mu", 3: "3e1mu", 4: "4e",
    }).to_numpy()
    for channel in ("4e", "4mu", "2e2mu"):
        selected[f"is_{channel}"] = (selected["channel"] == channel).astype(int)
    selected["sample"] = path.stem
    selected["source_file"] = f"{folder}/{path.name}"
    selected["year"] = year
    selected["process"] = process
    selected["sample_type"] = sample_type
    selected["label"] = label  # Higgs=1, background=0, real data=-1.
    return selected, cutflow


def main():
    inputs = {}
    for folder in ("MC", "data"):
        inputs[folder] = sorted((BASE / folder).glob("*.csv"))
        if not inputs[folder] and folder == "MC":
            raise FileNotFoundError(
                f"No CSV files found in {BASE / folder}. "
                "Place prepare_data_mass_normalized.py beside the raw MC folder."
            )
        for path in inputs[folder]:
            sample_info(path, folder)  # Check sample names before writing.

    OUTPUT.mkdir(parents=True, exist_ok=True)
    all_cutflows = []
    empty_schema = None
    for folder, files in inputs.items():
        destination = OUTPUT / folder
        destination.mkdir(parents=True, exist_ok=True)
        combined = OUTPUT / ("data_selected.csv" if folder == "data" else "mc_selected.csv")
        if not files:
            empty_schema.to_csv(combined, index=False)
            print("\nNo raw data CSVs found; wrote an empty data_selected.csv.")
            continue
        for file_number, path in enumerate(files):
            selected, cutflow = prepare_sample(path, folder)
            empty_schema = selected.iloc[:0]
            selected.to_csv(destination / f"{path.stem}_selected.csv", index=False)
            selected.to_csv(
                combined, mode="w" if file_number == 0 else "a",
                header=(file_number == 0), index=False,
            )
            all_cutflows.extend(cutflow)
            print(f"\n{folder}/{path.name}")
            for row in cutflow:
                print(f"  {row['n_events']:>9,}  {row['cut']}")

    pd.DataFrame(all_cutflows).to_csv(OUTPUT / "cutflow.csv", index=False)
    print(f"\nSaved selected events and cutflow to: {OUTPUT}")
    print("No paper pT, eta, Z-mass or four-lepton-mass thresholds were applied.")
    print("Baseline requires two disjoint SFOS pairs in both MC and collision data.")
    print("Four-vectors are divided by each event's m4l: total invariant square = 1.")
    print("m4l is retained in physical GeV for plotting, not as an NN input.")
    print("Train only on mc_selected.csv; real data are in data_selected.csv.")
    print("Run train_nn_mass_normalized.py, then plot_score_thresholds.py.")


if __name__ == "__main__":
    main()
