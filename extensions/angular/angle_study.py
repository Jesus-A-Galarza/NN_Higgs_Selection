"""Study the archived score at fixed kinematics using the original MC fold."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2


WORK = Path(__file__).resolve().parent
ARCHIVE = WORK.parents[1]
sys.path.insert(0, str(ARCHIVE / "combined_work/vendor_study"))
from physics_inputs import LEPTON_COLUMNS, prepare_sample


SCORE_CUT = 0.5026272261738225
PHI_TARGETS = (15.0, 75.0)
ANGLE_LIMITS = {"phi": 90.0, "theta_star": 1.0, "theta1": 1.0, "theta2": 1.0}
MASS_EDGES = (
    (120, 125, 130),
    (40, 75, 85, 95, 105, 120),
    (12, 18, 24, 30, 40, 50, 120),
)
FINE_MASS_EDGES = (
    (120, 122.5, 125, 127.5, 130),
    (40, 65, 75, 85, 90, 95, 100, 110, 120),
    (12, 15, 18, 21, 24, 27, 30, 35, 40, 50, 120),
)


def unit(vec):
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    if np.any(norm <= 1e-12):
        raise ValueError("Degenerate angular axis")
    return vec / norm


def mass(p4):
    return np.sqrt(p4[..., 0] ** 2 - np.sum(p4[..., 1:] ** 2, axis=-1))


def velocity(p4):
    return p4[..., 1:] / p4[..., :1]


def boost(p4, beta):
    """Transform to a frame moving at beta, with an object axis on p4."""
    gamma = 1 / np.sqrt(1 - np.sum(beta**2, axis=-1))
    dot = np.einsum("nki,ni->nk", p4[..., 1:], beta)
    coefficient = gamma**2 / (gamma + 1)
    factor = coefficient[:, None] * dot - gamma[:, None] * p4[..., 0]
    energy = gamma[:, None] * (p4[..., 0] - dot)
    momentum = p4[..., 1:] + factor[..., None] * beta[:, None, :]
    return np.concatenate((energy[..., None], momentum), axis=-1)


def decay_angles(p4):
    """Inputs within each pair are ordered negative lepton, positive lepton."""
    beta = velocity(p4.sum(axis=1))
    rest = boost(p4, beta)
    pairs = rest.reshape(-1, 2, 2, 4).sum(axis=2)
    axes = unit(pairs[..., 1:])
    normal1 = unit(np.cross(rest[:, 0, 1:], rest[:, 1, 1:]))
    normal2 = unit(np.cross(rest[:, 2, 1:], rest[:, 3, 1:]))
    cos_phi = np.einsum("ni,ni->n", normal1, normal2)
    sin_phi = np.einsum("ni,ni->n", axes[:, 0], np.cross(normal1, normal2))
    phi_signed = np.arctan2(sin_phi, cos_phi)
    phi = np.degrees(np.arccos(np.clip(abs(cos_phi), 0, 1)))

    beams = np.broadcast_to([[1., 0., 0., 1.], [1., 0., 0., -1.]], (len(p4), 2, 4))
    directions = unit(boost(beams, beta)[..., 1:])
    beam_axis = unit(directions[:, 0] - directions[:, 1])
    theta_star = abs(np.einsum("ni,ni->n", axes[:, 0], beam_axis))
    result = {"phi": phi, "phi_signed": phi_signed, "theta_star": theta_star}
    for pair in range(2):
        negative = boost(rest[:, 2 * pair : 2 * pair + 1], velocity(pairs[:, pair]))
        direction = unit(negative[:, 0, 1:])
        result[f"theta{pair + 1}"] = abs(np.einsum("ni,ni->n", direction, axes[:, pair]))
    return result


def reconstruct_sample(model):
    archive_file = ARCHIVE / "combined_results/mc_fit_inputs.npz"
    with np.load(archive_file, allow_pickle=False) as saved:
        in_window = (saved["m4l"] >= 120) & (saved["m4l"] < 130)
        process = saved["group"] // 6
        use = saved["selection_B"] & in_window & (process < 2)
        use &= saved["test"] | saved["validation"]
        reference = pd.DataFrame({
            "entry_id": saved["entry_id"][use],
            "m4l": saved["m4l"][use],
            "weight": saved["weight"][use],
            "group": saved["stat_group"][use],
            "category": saved["group"][use] % 6,
            "process": np.where(process[use] == 0, "higgs", "zz"),
            "fold": np.where(saved["test"][use], "test", "validation"),
            "pass_nn": saved["selection_N"][use],
        }).set_index("entry_id").sort_index()

    audit = json.loads((ARCHIVE / "event_cache/preparation_audit.json").read_text())["MC"]
    raw_folder = ARCHIVE / "raw_input/MC"
    tables = {"p4": [], "pid": []}
    row_frames = []
    offset = 0
    for record in audit:
        path = raw_folder / (record["sample"] + ".csv")
        count = record["retained"]
        target = reference.loc[offset : offset + count - 1].copy()
        if not target.empty:
            raw = pd.read_csv(path, dtype={"Run": str, "Event": str}, float_precision="round_trip")
            prepared, _ = prepare_sample(path, "MC", raw, 0)
            values = prepared[LEPTON_COLUMNS].astype(np.float64).assign(event_weight=1.)
            digest = pd.util.hash_pandas_object(values, index=False).to_numpy()
            keys = prepared[["Run", "Event"]].astype(str).assign(digest=digest)
            prepared = prepared.loc[~keys.duplicated()]
            if len(prepared) != count or len(raw) != record["raw"]:
                raise ValueError(f"Original sample counts changed for {path.name}")
            selected = prepared.iloc[target.index.to_numpy() - offset]
            np.testing.assert_allclose(selected.m4l, target.m4l, atol=1e-9, rtol=0)
            np.testing.assert_array_equal(selected.process, target.process)
            target["score"] = model["pipeline"].predict_proba(selected[model["features"]])[:, 1]
            np.testing.assert_array_equal(target.score > SCORE_CUT, target.pass_nn)
            for name in ("mZ1", "mZ2", "channel", "year"):
                target[name] = selected[name].to_numpy()
            indices = selected[["Z1_l1", "Z1_l2", "Z2_l1", "Z2_l2"]].to_numpy() - 1
            charge = selected[[f"Q{i}" for i in range(1, 5)]].to_numpy()
            paired_charges = np.take_along_axis(charge, indices, axis=1)
            order = np.argsort(paired_charges.reshape(-1, 2, 2), axis=2, kind="stable")
            indices = np.take_along_axis(indices.reshape(-1, 2, 2), order, axis=2).reshape(-1, 4)
            ordered = np.arange(len(target))[:, None], indices
            p4 = selected[
                [f"{component}{i}" for i in range(1, 5) for component in ("E", "px", "py", "pz")]
            ].to_numpy().reshape(-1, 4, 4)[ordered]
            pid = np.abs(selected[[f"PID{i}" for i in range(1, 5)]].to_numpy()[ordered])
            np.testing.assert_allclose(
                mass(p4.reshape(-1, 2, 2, 4).sum(axis=2)),
                target[["mZ1", "mZ2"]].to_numpy(), atol=1e-7, rtol=0,
            )
            tables["p4"].append(p4)
            tables["pid"].append(pid)
            row_frames.append(target)
            print(f"Verified {path.stem}: {len(target):,} candidates", flush=True)
        offset += count

    rows = pd.concat(row_frames)
    np.testing.assert_array_equal(rows.index, reference.index)
    four_vectors = {name: np.concatenate(vectors) for name, vectors in tables.items()}
    for name, values in decay_angles(four_vectors["p4"]).items():
        rows[name] = values
    rows.to_pickle(WORK / "angular_candidates.pkl")
    np.savez_compressed(WORK / "angular_four_vectors.npz", **four_vectors)
    return rows, four_vectors


def group_sums(values, codes, count):
    block = np.zeros((count,) + values.shape[1:])
    np.add.at(block, codes, values)
    return block


def bin_indices(values, edges):
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


def fit_retention(frame, angle, mass_edges, angle_bins=4):
    """Linear probability model with mass-stratum effects and grouped errors."""
    w = frame.weight.to_numpy(float)
    y = frame.pass_nn.to_numpy(float)
    mass_names = ["m4l", "mZ1", "mZ2"]
    masses = frame[mass_names].to_numpy()
    cells = [bin_indices(column, edges) for column, edges in zip(masses.T, mass_edges)]
    _, strata = np.unique(np.column_stack([frame.category.to_numpy(), *cells]), axis=0, return_inverse=True)
    strata_count = int(strata.max()) + 1
    if angle == "phi_signed":
        angle_edges = np.linspace(-np.pi, np.pi, angle_bins + 1)
    else:
        angle_edges = np.linspace(0, ANGLE_LIMITS[angle], angle_bins + 1)
    sensitivity_bin = bin_indices(frame[angle].to_numpy(), angle_edges)
    angle_basis = np.eye(angle_bins)[:, 1:]
    angular = angle_basis[sensitivity_bin]
    continuous = (masses - [125, 91, 25]) / [5, 20, 15]
    design = np.column_stack((continuous, angular))

    weights_by_stratum = group_sums(w, strata, strata_count)
    data = np.column_stack((y, design))
    means = group_sums(w[:, None] * data, strata, strata_count) / weights_by_stratum[:, None]
    within = data - means[strata]
    a = within[:, 1:]
    hessian = a.T @ (w[:, None] * a)
    inverse = np.linalg.inv(hessian)
    coefficients = inverse @ (a.T @ (w * within[:, 0]))
    residual = within[:, 0] - a @ coefficients
    _, groups = np.unique(frame.group, return_inverse=True)
    group_count = int(groups.max()) + 1
    scores = group_sums((w * residual)[:, None] * a, groups, group_count)
    delta = scores @ inverse
    correction = (group_count / (group_count - 1)) * (
        (len(frame) - 1) / (len(frame) - strata_count - design.shape[1])
    )
    cov = correction * delta.T @ delta
    angle_terms = slice(continuous.shape[1], None)
    b = coefficients[angle_terms]
    cov_b = cov[angle_terms, angle_terms]
    test = float(b @ np.linalg.solve(cov_b, b))

    overall = np.average(y, weights=w)
    composition = np.average(angular, weights=w, axis=0)
    contrasts = angle_basis - composition
    adjusted = overall + contrasts @ b
    average_delta = w / w.sum() * (y - overall - (angular - composition) @ b)
    group_delta = group_sums(average_delta, groups, group_count)
    prediction_delta = group_delta[:, None] + delta[:, angle_terms] @ contrasts.T
    se = np.sqrt(correction * np.sum(prediction_delta**2, axis=0))

    total_angle_w = np.bincount(sensitivity_bin, weights=w, minlength=angle_bins)
    pass_angle_w = np.bincount(sensitivity_bin, weights=w * y, minlength=angle_bins)
    raw = pass_angle_w / total_angle_w
    df = angle_bins - 1
    return {
        "n": len(frame), "groups": group_count, "strata": strata_count, "overall": overall,
        "angle_counts": np.bincount(sensitivity_bin, minlength=angle_bins).tolist(),
        "raw": raw.tolist(), "adjusted": adjusted.tolist(), "se": se.tolist(),
        "difference_high_low": float(b[-1]), "difference_se": float(np.sqrt(cov_b[-1, -1])),
        "wald_chi2": test, "p": float(chi2.sf(test, df)), "df": df,
    }


def rotate_second_pair(p4, phi_original, target):
    beta = velocity(p4.sum(axis=1))
    rest = boost(p4, beta)
    axis = unit(rest[:, :2, 1:].sum(axis=1))
    target = np.radians(target)
    target_signed = np.arctan2(
        np.copysign(np.sin(target), np.sin(phi_original)),
        np.copysign(np.cos(target), np.cos(phi_original)),
    )
    delta = target_signed - phi_original
    v = rest[:, 2:, 1:].copy()
    a = axis[:, None, :]
    cos = np.cos(delta)[:, None, None]
    sin = np.sin(delta)[:, None, None]
    rest[:, 2:, 1:] = v * cos + np.cross(a, v) * sin + a * np.sum(a * v, axis=-1, keepdims=True) * (1 - cos)
    return boost(rest, -beta)


def pt_eta(p4):
    pt = np.linalg.norm(p4[:, :, 1:3], axis=2)
    return pt, np.arcsinh(p4[:, :, 3] / pt)


def score_rotations(p4, frame, pt, model):
    order = np.argsort(-pt, axis=1, kind="stable")
    ranked = np.take_along_axis(p4, order[..., None], axis=1)
    ranked /= frame.m4l.to_numpy()[:, None, None]
    x, y = ranked[:, :, 1].copy(), ranked[:, :, 2].copy()
    scores = []
    for azimuth in np.arange(8) * (np.pi / 4):
        cos, sin = np.cos(azimuth), np.sin(azimuth)
        ranked[:, :, 1] = x * cos - y * sin
        ranked[:, :, 2] = x * sin + y * cos
        features = pd.DataFrame(ranked.reshape(-1, 16), columns=model["features"])
        scores.append(model["pipeline"].predict_proba(features)[:, 1])
    return np.column_stack(scores)


def rotate_scores(frame, p4, pid, model, config):
    reco = []
    cuts = config["paper_cuts"]
    original_angles = decay_angles(p4)
    electron = pid == 11
    pt_min = np.where(electron, cuts["electron_pt_min"], cuts["muon_pt_min"])
    eta_max = np.where(electron, cuts["electron_abs_eta_max"], cuts["muon_abs_eta_max"])
    for target in PHI_TARGETS:
        rotated = rotate_second_pair(p4, original_angles["phi_signed"], target)
        angles = decay_angles(rotated)
        np.testing.assert_allclose(angles["phi"], target, atol=1e-7, rtol=0)
        for name in ("theta1", "theta2", "theta_star"):
            np.testing.assert_allclose(angles[name], original_angles[name], atol=1e-8, rtol=0)
        np.testing.assert_allclose(mass(rotated.sum(axis=1)), frame.m4l, atol=1e-8, rtol=0)
        np.testing.assert_allclose(
            mass(rotated.reshape(-1, 2, 2, 4).sum(axis=2)),
            frame[["mZ1", "mZ2"]], atol=1e-8, rtol=0,
        )
        pt, eta = pt_eta(rotated)
        scores = score_rotations(rotated, frame, pt, model)
        kinematic_pass = ((pt > pt_min) & (abs(eta) < eta_max)).all(axis=1)
        # Flavors and charges are unchanged. The mixed-flavor pairing is unique.
        # The two dilepton masses and their Z1/Z2 order were verified above.
        reco.append((scores, kinematic_pass))
    return reco


def weighted_pair_result(frame, scores15, scores75):
    w = frame.weight.to_numpy()
    _, groups = np.unique(frame.group, return_inverse=True)
    n_groups = int(groups.max()) + 1
    k15, k75 = scores15 > SCORE_CUT, scores75 > SCORE_CUT
    indicators = {
        "keep15": k15,
        "keep75": k75,
        "difference": k75.astype(float) - k15,
        "flip": k15 != k75,
        "abs_score_change": abs(scores75 - scores15),
    }
    result = {"n": len(frame), "groups": n_groups}
    for name, values in indicators.items():
        if values.ndim == 2:
            values = values.mean(axis=1)
        estimate = np.average(values, weights=w)
        centered = group_sums(w * (values - estimate), groups, n_groups)
        se = np.linalg.norm(centered) / w.sum() * np.sqrt(n_groups / (n_groups - 1))
        result[name] = {"estimate": float(estimate), "se": float(se)}
    return result


def holm(p_values):
    ordered = sorted(p_values, key=p_values.get)
    maximum = 0.
    adjusted = {}
    for i, key in enumerate(ordered):
        maximum = max(maximum, min(1., (len(ordered) - i) * p_values[key]))
        adjusted[key] = maximum
    return adjusted


def main():
    model = joblib.load(ARCHIVE / "event_cache/nn0_reconstructed.joblib")
    config = json.loads((ARCHIVE / "working/sfos_normalized/run_config.json").read_text())
    cached = WORK / "angular_candidates.pkl"
    if cached.exists():
        frame = pd.read_pickle(cached)
        with np.load(WORK / "angular_four_vectors.npz", allow_pickle=False) as vectors:
            four_vectors = {name: vectors[name] for name in vectors.files}
    else:
        frame, four_vectors = reconstruct_sample(model)

    summaries = {
        "observed": {}, "fine_mass": {}, "signed_plane": {}, "rotated": {}, "azimuth_average": {},
        "score_cut": SCORE_CUT,
    }
    for fold in ("test", "validation"):
        summaries["observed"][fold] = {}
        for process in ("higgs", "zz"):
            sample = frame.loc[frame.fold.eq(fold) & frame.process.eq(process)]
            summaries["observed"][fold][process] = {
                key: fit_retention(sample, key, MASS_EDGES) for key in ANGLE_LIMITS
            }
            if fold == "test":
                summaries["fine_mass"][process] = fit_retention(sample, "phi", FINE_MASS_EDGES)
                summaries["signed_plane"][process] = fit_retention(
                    sample, "phi_signed", MASS_EDGES, angle_bins=8,
                )

    test = summaries["observed"]["test"]
    for variables in (("phi",), ("theta_star", "theta1", "theta2")):
        probabilities = {(p, a): test[p][a]["p"] for p in test for a in variables}
        for (process, angle), value in holm(probabilities).items():
            test[process][angle]["p_holm"] = value

    for process in ("higgs", "zz"):
        select = frame.fold.eq("test") & frame.process.eq(process) & frame.channel.eq("2e2mu")
        source = frame.loc[select]
        p4 = four_vectors["p4"][select.to_numpy()]
        pid = four_vectors["pid"][select.to_numpy()]
        (scores15, pass15), (scores75, pass75) = rotate_scores(source, p4, pid, model, config)
        both = pass15 & pass75
        result = weighted_pair_result(source.loc[both], scores15[both, 0], scores75[both, 0])
        result["original_n"] = len(source)
        result["both_baseline_fraction"] = float(np.average(both, weights=source.weight))
        summaries["rotated"][process] = result
        summaries["azimuth_average"][process] = weighted_pair_result(
            source.loc[both], scores15[both], scores75[both],
        )

    output = WORK / "results" / "angle_results.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n")
    print(f"Saved {output.relative_to(WORK)}", flush=True)


if __name__ == "__main__":
    main()
