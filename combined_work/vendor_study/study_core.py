"""Shared physics selections, immutable identities, and comparison statistics."""
from pathlib import Path
import hashlib
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn

import network_training as trainer

ROOT = Path(__file__).resolve().parent
FEATURES = list(trainer.FEATURES)
CUTS = {
    "electron_pt": "Electron pT > 7 GeV",
    "muon_pt": "Muon pT > 5 GeV",
    "electron_eta": "Electron |eta| < 2.5",
    "muon_eta": "Muon |eta| < 2.4",
    "sfos": "Two disjoint SFOS pairs",
    "z1_mass": "40 < mZ1 < 120 GeV",
    "z2_mass": "12 < mZ2 < 120 GeV",
    "m4l": "m4l > 100 GeV",
}
METHOD_NAMES = {
    "baseline": "Baseline (no paper cuts)",
    "paper": "Paper kinematics (partial reproduction)",
    "pt": "pT preselection",
    "nn0": "NN0",
    "pt_nn0": "pT + fixed NN0",
    "pt_nnp": "pT + retrained NNpT",
    "paper_nn0": "Paper kinematics + NN0",
}
for _key, _label in CUTS.items():
    METHOD_NAMES[f"cut_{_key}"] = _label
    METHOD_NAMES[f"cut_{_key}_nn0"] = f"{_label} + NN0"


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_json(value), indent=2, ensure_ascii=False,
                               allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(clean_json(value), sort_keys=True).encode()).hexdigest()


def versions():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__}


def apply_cut_labels(cfg):
    p = cfg["paper_cuts"]
    CUTS.update({
        "electron_pt": f"Electron pT > {p['electron_pt_min']:g} GeV",
        "muon_pt": f"Muon pT > {p['muon_pt_min']:g} GeV",
        "electron_eta": f"Electron |eta| < {p['electron_abs_eta_max']:g}",
        "muon_eta": f"Muon |eta| < {p['muon_abs_eta_max']:g}",
        "z1_mass": f"{p['z1_mass_min']:g} < mZ1 < {p['z1_mass_max']:g} GeV",
        "z2_mass": f"{p['z2_mass_min']:g} < mZ2 < {p['z2_mass_max']:g} GeV",
        "m4l": f"m4l > {p['four_lepton_mass_min']:g} GeV",
    })
    for key, label in CUTS.items():
        METHOD_NAMES[f"cut_{key}"] = label
        METHOD_NAMES[f"cut_{key}_nn0"] = label + " + NN0"


def load_config(path=None):
    path = Path(path or ROOT / "study_config.json").resolve()
    cfg = read_json(path)
    if cfg["event_weight_column"] and cfg["sample_weights_csv"]:
        raise ValueError("Choose an event-weight column OR a sample-weight table.")
    if cfg["sample_weights_csv"]:
        cfg["sample_weights_csv"] = str((path.parent / cfg["sample_weights_csv"]).resolve())
    for name in ("split_seed", "bootstrap_seed"):
        if not isinstance(cfg[name], int) or not 0 <= cfg[name] < 2**32:
            raise ValueError(f"{name} must be a 32-bit nonnegative integer.")
    if not cfg["training_seeds"] or len(set(cfg["training_seeds"])) != len(cfg["training_seeds"]):
        raise ValueError("Provide distinct training seeds.")
    if any(not isinstance(s, int) or not 0 <= s < 2**32 for s in cfg["training_seeds"]):
        raise ValueError("Training seeds must be 32-bit nonnegative integers.")
    for name in ("epochs", "patience", "max_train_per_class", "chunk_size", "surrogate_depth"):
        if not isinstance(cfg[name], int) or cfg[name] < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if cfg["bootstrap_replicates"] < 0:
        raise ValueError("bootstrap_replicates cannot be negative.")
    for name in ("thresholds", "signal_efficiency_targets"):
        values = np.asarray(cfg[name], float)
        if len(values) == 0 or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"{name} must contain finite values in [0, 1].")
        cfg[name] = sorted(set(values.tolist()))
    if cfg["primary_region"] not in cfg["regions"] and cfg["primary_region"] != "global":
        raise ValueError("primary_region is not defined.")
    if "z_control" not in cfg["regions"]:
        raise ValueError("Keep a z_control region for the data/MC validation plots.")
    for name, bounds in cfg["regions"].items():
        if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError(f"Invalid region: {name}.")
    p = cfg["paper_cuts"]
    if not np.isfinite(list(p.values())).all() or min(p.values()) <= 0:
        raise ValueError("Cut values must be finite and positive.")
    for boson in ("z1", "z2"):
        if p[f"{boson}_mass_min"] >= p[f"{boson}_mass_max"]:
            raise ValueError("Mass-window lower limits must be smaller than upper limits.")
    bins = cfg["mass_bins"]
    if not np.isfinite(list(bins.values())).all() or bins["step"] <= 0 or bins["max"] <= bins["min"]:
        raise ValueError("Invalid mass bins.")
    return cfg


def add_cuts(frame, cfg):
    """Evaluate every paper family independently in physical GeV."""
    p = cfg["paper_cuts"]
    pid = np.abs(frame[[f"PID{i}" for i in range(1, 5)]].to_numpy(float))
    pt = frame[[f"pt{i}" for i in range(1, 5)]].to_numpy(float)
    eta = np.abs(frame[[f"eta{i}" for i in range(1, 5)]].to_numpy(float))
    electron, muon = pid == 11, pid == 13
    # A cut on a flavor absent from an event is vacuously satisfied.
    frame["cut_electron_pt"] = (~electron | (pt > p["electron_pt_min"])).all(axis=1)
    frame["cut_muon_pt"] = (~muon | (pt > p["muon_pt_min"])).all(axis=1)
    frame["cut_electron_eta"] = (~electron | (eta < p["electron_abs_eta_max"])).all(axis=1)
    frame["cut_muon_eta"] = (~muon | (eta < p["muon_abs_eta_max"])).all(axis=1)
    frame["cut_sfos"] = frame["has_sfos_pairing"].fillna(False).astype(bool)
    frame["cut_z1_mass"] = frame["mZ1"].gt(p["z1_mass_min"]) & frame["mZ1"].lt(p["z1_mass_max"])
    frame["cut_z2_mass"] = frame["mZ2"].gt(p["z2_mass_min"]) & frame["mZ2"].lt(p["z2_mass_max"])
    frame["cut_m4l"] = frame["m4l"].gt(p["four_lepton_mass_min"])
    frame["sel_pt"] = frame["cut_electron_pt"] & frame["cut_muon_pt"]
    frame["sel_paper"] = frame[[f"cut_{key}" for key in CUTS]].all(axis=1)
    return frame


def eligibility(frame, method):
    if method in ("baseline", "nn0"):
        return np.ones(len(frame), dtype=bool)
    if method in ("pt", "pt_nn0", "pt_nnp"):
        return frame["sel_pt"].to_numpy(bool)
    if method in ("paper", "paper_nn0"):
        return frame["sel_paper"].to_numpy(bool)
    column = method.removesuffix("_nn0")
    if column not in frame:
        raise ValueError(f"Unknown selection: {method}")
    return frame[column].to_numpy(bool)


def is_network(method):
    return method in ("nn0", "pt_nn0", "pt_nnp", "paper_nn0") or method.endswith("_nn0")


def methods():
    fixed = ["baseline", "paper", "pt"] + [f"cut_{key}" for key in CUTS]
    networks = ["nn0", "pt_nn0", "pt_nnp", "paper_nn0"] + [f"cut_{key}_nn0" for key in CUTS]
    return fixed, networks


def select(frame, method, threshold=None):
    keep = eligibility(frame, method)
    if not is_network(method):
        return keep
    if threshold is None or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("A network selection needs a finite threshold in [0, 1].")
    score = frame["score_nnp" if method == "pt_nnp" else "score_nn0"].to_numpy(float)
    if not np.isfinite(score[keep]).all():
        raise ValueError(f"Missing/nonfinite scores among eligible rows for {method}.")
    # t=0 is the explicit no-score-cut endpoint. Preselection still applies.
    if threshold == 0:
        return keep
    return keep & (score > threshold)


def region_mask(frame, cfg, name):
    if name == "global":
        return np.ones(len(frame), dtype=bool)
    lo, hi = cfg["regions"][name]
    if name == "z_control":
        return frame.m4l.gt(lo).to_numpy() & frame.m4l.lt(hi).to_numpy()
    return frame.m4l.ge(lo).to_numpy() & frame.m4l.lt(hi).to_numpy()


def scopes(frame):
    result = {"higgs": frame.label.eq(1).to_numpy(),
              "background": frame.label.eq(0).to_numpy()}
    for process in sorted(frame.loc[frame.label.eq(0), "process"].unique()):
        result[str(process)] = frame.process.eq(process).to_numpy()
    return result


def basic_metrics(frame, mask, region):
    w = frame.event_weight.to_numpy(float)
    rows = []
    for scope, part in scopes(frame).items():
        base = region & part
        passed = base & mask
        total, kept = w[base].sum(), w[passed].sum()
        rows.append({"scope": scope, "baseline_entries": int(base.sum()),
                     "passed_entries": int(passed.sum()), "baseline_sumw": total,
                     "passed_sumw": kept, "efficiency": kept / total if total > 0 else np.nan})
    return rows


def matched_threshold(frame, method, region, target):
    """Tightest empirical threshold with epsilon_S >= target; do not interpolate."""
    signal = region & frame.label.eq(1).to_numpy()
    w = frame.event_weight.to_numpy(float)
    denominator = w[signal].sum()
    if denominator <= 0:
        return np.nan, "no_baseline_signal"
    pool = signal & eligibility(frame, method) & (w > 0)
    maximum = w[pool].sum() / denominator
    if target > maximum + 1e-12:
        return np.nan, "unreachable_signal_efficiency"
    if target <= 0:
        return 1.0, "ok"
    scores = frame.loc[pool, "score_nnp" if method == "pt_nnp" else "score_nn0"].to_numpy(float)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite signal scores during threshold selection.")
    order = np.argsort(-scores, kind="stable")
    cumulative = np.cumsum(w[pool][order])
    index = min(int(np.searchsorted(cumulative, target * denominator, side="left")), len(order) - 1)
    threshold = max(0.0, float(np.nextafter(scores[order[index]], -np.inf)))
    return threshold, "ok"


def prepared_manifest(output):
    output = Path(output)
    manifest = read_json(output / "prepared_manifest.json")
    for rel, expected in manifest["artifacts"].items():
        if sha256(output / rel) != expected:
            raise ValueError(f"Prepared artifact changed: {rel}. Use a new output directory.")
    return manifest


def training_manifest(output, verify=True):
    output = Path(output)
    manifest = read_json(output / "training_manifest.json")
    if sha256(output / "prepared_manifest.json") != manifest["prepared_manifest_sha256"]:
        raise ValueError("Training and preparation fingerprints disagree.")
    if verify:
        for rel, expected in manifest["artifacts"].items():
            if sha256(output / rel) != expected:
                raise ValueError(f"Training artifact changed: {rel}.")
    return manifest


def load_mc(output, split=None, features=False, extra=False):
    output = Path(output)
    columns = {"entry_id", "sample", "Run", "Event", "year", "process", "sample_type",
               "label", "channel", "m4l", "mZ1", "mZ2", "event_weight", "sel_pt", "sel_paper"}
    columns.update(f"cut_{key}" for key in CUTS)
    if features:
        columns.update(FEATURES)
    if extra:
        columns.update(f"{name}_rank{k}" for k in range(1, 5) for name in ("pt", "eta", "absPID"))
        columns.update(f"dR_rank{i}{j}" for i in range(1, 5) for j in range(i + 1, 5))
    manifest = pd.read_csv(output / "split_manifest.csv", usecols=["entry_id", "_stat_group", "split"])
    if split is not None:
        manifest = manifest.loc[manifest.split.eq(split)].copy()
    ids = pd.Index(manifest.entry_id)
    parts = []
    for part in pd.read_csv(output / "processed/mc_selected.csv", usecols=lambda c: c in columns,
                            dtype={"Run": str, "Event": str}, chunksize=100000, float_precision="round_trip"):
        if split is not None:
            part = part.loc[part.entry_id.isin(ids)]
        parts.append(part)
    frame = pd.concat(parts, ignore_index=True).merge(manifest, on="entry_id", validate="one_to_one")
    if len(frame) != len(manifest):
        raise ValueError("Prepared MC and the split manifest have different row identities.")
    return frame.reset_index(drop=True)


def load_data(output):
    path = Path(output) / "processed/data_selected.csv"
    frame = pd.read_csv(path, dtype={"Run": str, "Event": str}, float_precision="round_trip")
    frame["_stat_group"] = np.arange(len(frame))
    return frame


def load_validation(output, seed):
    frame = load_mc(output, "validation")
    scores = pd.read_csv(Path(output) / f"models/seed_{seed}/validation_scores.csv", float_precision="round_trip")
    frame = frame.merge(scores, on="entry_id", validate="one_to_one")
    return frame


def predict_frame(output, frame, seed):
    frame = frame.copy()
    for scenario, column in (("baseline", "score_nn0"), ("pt_retrained", "score_nnp")):
        bundle = joblib.load(Path(output) / f"models/seed_{seed}/{scenario}/model.joblib")
        allowed = np.ones(len(frame), bool) if scenario == "baseline" else frame.sel_pt.to_numpy(bool)
        score = np.full(len(frame), np.nan)
        indices = np.flatnonzero(allowed)
        for start in range(0, len(indices), 100000):
            rows = indices[start:start + 100000]
            score[rows] = bundle["pipeline"].predict_proba(frame.iloc[rows][FEATURES])[:, 1]
        frame[column] = score
    return frame


def mass_edges(cfg):
    b = cfg["mass_bins"]
    edges = np.arange(b["min"], b["max"], b["step"])
    return np.r_[edges, b["max"]]


def histogram(frame, values, edges, mask=None):
    """Sum candidate weights; cluster variance retains candidates sharing IDs."""
    values = np.asarray(values, float)
    nbins = len(edges) - 1
    bins = np.searchsorted(edges, values, side="right") - 1
    bins[values == edges[-1]] = nbins - 1
    valid = (bins >= 0) & (bins < nbins) & np.isfinite(values)
    if mask is not None:
        valid &= np.asarray(mask, bool)
    w = frame.event_weight.to_numpy(float)[valid]
    b = bins[valid]
    sums = np.bincount(b, weights=w, minlength=nbins)
    if not valid.any():
        return sums, np.zeros(nbins)
    groups = frame._stat_group.to_numpy(np.int64)[valid]
    keys, inverse = np.unique(groups * nbins + b, return_inverse=True)
    cluster_sum = np.bincount(inverse, weights=w)
    variance = np.bincount(keys % nbins, weights=cluster_sum**2, minlength=nbins)
    return sums, variance


def efficiency_interval(passed, total, variance):
    """Approximate 68% Wilson interval using cluster effective counts."""
    total = np.asarray(total, float)
    efficiency = np.divide(passed, total, out=np.full_like(total, np.nan), where=total > 0)
    neff = np.divide(total**2, variance, out=np.zeros_like(total), where=variance > 0)
    inv = np.divide(1.0, neff, out=np.full_like(total, np.nan), where=neff > 0)
    center = (efficiency + inv / 2) / (1 + inv)
    radius = np.sqrt(efficiency * (1 - efficiency) * inv + inv**2 / 4) / (1 + inv)
    return efficiency, np.maximum(0, center - radius), np.minimum(1, center + radius)


def paired_bootstrap(frame, region, masks, replicates, seed):
    """Stratified paired group bootstrap, with fixed fitted models/thresholds.

    Return efficiency draws per process, Higgs, and the available BG mixture.
    Resample independent ID groups within each process; the SAME multiplicity
    is used for every selection. MC composition and per-process group counts
    are conditioned on. This is not a generator/model systematic uncertainty.
    """
    count = len(masks)
    if replicates == 0:
        return {}
    rng = np.random.default_rng(seed)
    w = frame.event_weight.to_numpy(float)
    results, background_sums = {}, np.zeros((replicates, count + 1))
    for process in sorted(frame.process.unique()):
        chosen = region & frame.process.eq(process).to_numpy()
        positions = np.flatnonzero(chosen)
        if not len(positions):
            continue
        groups, inverse = np.unique(frame._stat_group.to_numpy()[positions], return_inverse=True)
        ngroups = len(groups)
        contributions = np.empty((ngroups, count + 1), float)
        contributions[:, 0] = np.bincount(inverse, weights=w[positions], minlength=ngroups)
        for column, mask in enumerate(masks, 1):
            contributions[:, column] = np.bincount(
                inverse, weights=w[positions] * np.asarray(mask, bool)[positions], minlength=ngroups)
        draws = np.empty((replicates, count + 1))
        probability = np.full(ngroups, 1 / ngroups)
        # Small batches limit memory for large independent-group counts.
        for start in range(0, replicates, 8):
            size = min(8, replicates - start)
            multiplicities = rng.multinomial(ngroups, probability, size=size)
            draws[start:start + size] = multiplicities @ contributions
        if process != "higgs":
            background_sums += draws
        denominator = draws[:, [0]]
        results[str(process)] = np.divide(draws[:, 1:], denominator,
                                          out=np.full((replicates, count), np.nan), where=denominator > 0)
    denominator = background_sums[:, [0]]
    results["background"] = np.divide(background_sums[:, 1:], denominator,
                                       out=np.full((replicates, count), np.nan), where=denominator > 0)
    return results


def percentile_interval(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan, 0
    low, high = np.quantile(values, [0.16, 0.84])
    return float(low), float(high), int(len(values))
