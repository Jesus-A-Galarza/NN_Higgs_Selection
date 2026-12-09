"""Compare the frozen 18 GeV cutoff with a two-region likelihood."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import chi2

WORK = Path(__file__).resolve().parent
SOURCE = WORK.parents[1]
ARCHIVE = SOURCE / "combined_results"
sys.path.insert(0, str(SOURCE / "combined_work"))
from likelihood import CATS, PROCS, Fit, Templates, load_kernel, rates

MASS = 125.0
LOW, HIGH = 80.0, 250.0
MODEL_NAMES = ("baseline", "pass", "split")
MC_CACHE = WORK / "mc_with_rejected_mask.npz"


class SplitTemplates:
    """Pack pass and fail along the bin axis. The six nuisances groups stay shared."""

    def __init__(self, passed, failed):
        self.passed = passed
        self.failed = failed

    def __call__(self, shape):
        return np.concatenate((self.passed(shape), self.failed(shape)), axis=2)


def prepare():
    with np.load(ARCHIVE / "mc_fit_inputs.npz", allow_pickle=False) as cache:
        data = {key: cache[key] for key in ("A", "B", "C", "weight", "group", "test", "selection_B", "selection_M18")}
    baseline, passed = data["selection_B"], data["selection_M18"]
    assert np.all(~passed | baseline)
    data["selection_R"] = baseline & ~passed
    np.savez(MC_CACHE, **data)
    load_kernel()


def histogram(values, groups, mask, width):
    count = int(round((HIGH - LOW) / width))
    bins = np.floor((values - LOW) / width).astype(int)
    good = mask & (bins >= 0) & (bins < count)
    return np.bincount(groups[good] * count + bins[good], minlength=6 * count).reshape(6, count).astype(float)


def data_histograms(width):
    with np.load(ARCHIVE / "data_fit_inputs.npz", allow_pickle=False) as data:
        baseline, passed = data["selection_B"], data["selection_M18"]
        assert np.all(~passed | baseline)
        failed = baseline & ~passed
        return tuple(histogram(data["mass"], data["category"], mask, width) for mask in (baseline, passed, failed))


def archive_starts(key):
    if key not in ("baseline", "pass"):
        return []
    name = "B" if key == "baseline" else "M18"
    archived = json.loads((ARCHIVE / f"fit_test_2GeV_{name}.json").read_text())
    return [
        np.asarray(archived[field]["shape"], float)
        for field in ("best", "background_only", "Asimov_background_only")
    ]


def optimize_fixed_mass(templates, counts, mu, starts):
    fit = Fit(templates, counts)
    fits = []
    for seed in (42, 142):
        opt = fit.optimize(mu=mu, mass=MASS, seed=seed, iterations=105, popsize=11, starts=starts)
        if not np.isfinite(opt["q"]) or opt["q"] >= 1e90:
            raise RuntimeError(f"No supported fit for seed {seed}, mu={mu}")
        fits.append(opt)
    best = min(fits, key=lambda fit: fit["q"])
    return best, abs(fits[0]["q"] - fits[1]["q"])


def fit_one(key, templates, counts, extra_starts):
    starts = archive_starts(key) + extra_starts
    nominal = templates([0, 0, 0])
    initial_expected = rates(nominal, [1, 1, 0, 0, 0])
    background = nominal[1:].sum(axis=0)
    support = {
        "signal_without_background_bins": int(np.sum((nominal[0] > 0) & (background <= 0))),
        "observed_without_background_bins": int(np.sum((counts > 0) & (background <= 0))),
        "observed_without_any_template_bins": int(np.sum((counts > 0) & (nominal.sum(axis=0) <= 0))),
    }
    expected_null, exp_delta = optimize_fixed_mass(templates, initial_expected, 0., starts)
    best, best_delta = optimize_fixed_mass(templates, counts, None, starts)
    null, null_delta = optimize_fixed_mass(templates, counts, 0., starts + [best["shape"]])
    fit_rates = rates(templates(best["shape"]), best["x"])
    expected_z = np.sqrt(max(0., expected_null["q"]))
    obs_z = np.sqrt(max(0., null["q"] - best["q"]))
    return {
        "observed_count": int(counts.sum()),
        "z_expected": float(expected_z),
        "z_observed_125": float(obs_z),
        "mu_observed_125": best["x"][0],
        "expected_null": expected_null,
        "observed_best": best,
        "observed_null": null,
        "seed_differences_in_q": {"asimov_null": exp_delta, "observed_best": best_delta, "observed_null": null_delta},
        "nominal_support": support,
    }, fit_rates


def data_vs_mc(width, observed, nominal):
    edges = LOW + width * np.arange(observed.shape[-1] + 1)
    regions = {"low_side": (80, 120), "peak": (120, 130), "high_side": (130, 250), "full": (80, 250)}
    summary = {}
    for label, (low, high) in regions.items():
        mask = (edges[:-1] >= low) & (edges[1:] <= high)
        if abs(mask.sum() * width - (high - low)) > 1e-8:
            raise ValueError(f"Reporting boundaries must align with {width:g} GeV bins")
        summary[label] = {
            "observed": int(observed[:, mask].sum()),
            "expected": dict(zip(PROCS, nominal[:, :, mask].sum(axis=(1, 2)).tolist())),
        }
    side_obs = summary["low_side"]["observed"] + summary["high_side"]["observed"]
    side_exp = sum(sum(summary[label]["expected"].values()) for label in ("low_side", "high_side"))
    alpha = 1 - 0.682689492137
    low = 0.5 * chi2.ppf(alpha / 2, 2 * side_obs) if side_obs else 0
    high = 0.5 * chi2.ppf(1 - alpha / 2, 2 * side_obs + 2)
    summary["sidebands"] = {"observed": side_obs, "expected_total": side_exp,
                            "data_mc": side_obs / side_exp, "ratio_68_counting_only": [low / side_exp, high / side_exp]}
    return summary


def run(width, fold):
    target = WORK / "results" / f"{fold}_{width:g}GeV"
    target.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    baseline, passed, failed = data_histograms(width)
    np.testing.assert_array_equal(baseline, passed + failed)
    templates = {key: Templates.from_cache(MC_CACHE, selection, fold, width)
                 for key, selection in (("baseline", "B"), ("pass", "M18"), ("fail", "R"))}
    tm_b, tm_p, tm_f = (templates[key] for key in ("baseline", "pass", "fail"))
    combined = SplitTemplates(tm_p, tm_f)
    for shape in ([0, 0, 0], [0, -0.38, 0.57], [-0.4, 0.8, -0.55]):
        np.testing.assert_allclose(tm_b(shape), tm_p(shape) + tm_f(shape), atol=2e-10, rtol=2e-12)
    if width == 2 and fold == "test":
        for tm, counts, key in ((tm_b, baseline, "B"), (tm_p, passed, "M18")):
            with np.load(ARCHIVE / f"spectrum_test_2GeV_{key}.npz") as source:
                np.testing.assert_array_equal(counts, source["observed"])
                np.testing.assert_allclose(tm([0, 0, 0]), source["templates_nominal"], rtol=2e-12, atol=2e-10)
    all_counts = np.concatenate((passed, failed), axis=1)
    report = {
        "fold": fold, "mass_GeV": MASS, "bin_width_GeV": width, "mass_range_GeV": [LOW, HIGH],
        "categories": list(CATS), "models": {},
        "regions": {
            "baseline": data_vs_mc(width, baseline, tm_b([0, 0, 0])),
            "pass": data_vs_mc(width, passed, tm_p([0, 0, 0])),
            "fail": data_vs_mc(width, failed, tm_f([0, 0, 0])),
        },
    }
    spectrum_files = {
        "mass_edges": LOW + width * np.arange(baseline.shape[-1] + 1),
        "baseline_observed": baseline, "pass_observed": passed, "fail_observed": failed,
        "baseline_nominal": tm_b([0, 0, 0]), "pass_nominal": tm_p([0, 0, 0]), "fail_nominal": tm_f([0, 0, 0]),
    }
    for key, tm, counts in zip(MODEL_NAMES, (tm_b, tm_p, combined), (baseline, passed, all_counts), strict=True):
        previous = [r[field]["shape"] for r in report["models"].values()
                    for field in ("expected_null", "observed_best", "observed_null")]
        result, fitted = fit_one(key, tm, counts, previous)
        report["models"][key] = result
        spectrum_files[key + "_fitted"] = fitted
        print(f"{fold} {width:g} GeV {key}: expected {result['z_expected']:.6f}, "
              f"observed {result['z_observed_125']:.6f}, support {result['nominal_support']}, "
              f"seed diffs {result['seed_differences_in_q']}", flush=True)
        (target / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(target / "spectra.npz", **spectrum_files)
    print(f"Completed in {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--width", type=float, default=2.0)
    parser.add_argument("--fold", choices=("test", "all"), default="test")
    options = parser.parse_args()
    if options.prepare:
        prepare()
    else:
        run(options.width, options.fold)
