# Reproduce the analysis

Run the commands from the repository root in a Python 3.12 environment. `requirements.txt` pins the libraries used for the NN and numerical fits. The numerical scripts write outputs in place, so use a fresh extraction or a separate checkout if you want to preserve the distributed results for comparison.

## Check the supplied results

```bash
python -m pip install -r requirements.txt
python combined_work/verify_saved_results.py
python combined_work/export_cut_results.py
```

The verifier checks the saved optima for six selections against the bundled arrays, compares the template histograms with an independent NumPy calculation, and checks the analytic gradients. The export script rebuilds the CSV and JSON catalogue of cut definitions and fit results. GCC is used for the histogram kernel when available on Linux. The scripts can use NumPy alone on Windows or when GCC is unavailable.

`SHA256SUMS.txt` records the files in the original ZIP. Check it before regenerating the results. On systems with `sha256sum`, run `sha256sum -c SHA256SUMS.txt`.

## Download and rebuild the original samples

```bash
python combined_work/download_inputs.py
python combined_work/build_events.py
python combined_work/prepare_comparison.py
python combined_work/make_figures.py
```

The first command retrieves 16 CSV files from the pinned MITJuniorLab repository and checks each SHA-256 hash. The public inputs occupy about 233 MiB in `raw_input/`. Event reconstruction and scoring create larger intermediate files in `event_cache/`. These generated files are ignored by Git. The training checkpoint and the validation scores used to verify it are included.

To repeat the original NN training, run `python combined_work/reconstruct_network.py` after `build_events.py` and before making scored caches in `prepare_comparison.py`. The reconstruction checks all original validation scores. The frozen score cutoffs require the validation agreement recorded by that script. The archived model reproduced the original scores to a maximum absolute difference of $1.36\times10^{-14}$.

## Repeat a likelihood fit or mass profile

The portable fit arrays support these commands with the archived inputs.

```bash
python combined_work/run_fits.py --selection M18 --fold test --width 2
python combined_work/profile_fits.py --selection M18 --fold test --width 2
```

Replace `M18` with `B`, `N`, `Q`, `Tree03`, or `Tree05` to repeat another selection. The historical baseline reproduction uses `--selection B --fold all --width 1`. Complete profiles and repeated optimizations can take several minutes. Check the saved objective values and fit support when comparing solutions. `combined_work/check_expected_binning.py` compares the 1, 2, and 5 GeV configurations.

## Repeat the rejected-region fit

```bash
python extensions/rejected_region/fit.py --prepare
python extensions/rejected_region/fit.py --fold test --width 2
```

The preparation step derives the rejected mask from the existing baseline and 18 GeV masks. The fit evaluates the baseline, the above-cut region, and the joint above/below fit. The script writes `results.json` and `spectra.npz` under `extensions/rejected_region/results/test_2GeV/`. Saved checks with 5 GeV bins and with full simulation are included. Repeat them with `--fold test --width 5` and `--fold all --width 2`.

## Repeat the angular study

```bash
python combined_work/download_inputs.py
python extensions/angular/angle_study.py
python extensions/angular/report.py
```

The angular script uses the downloaded CSVs, the archived NN, and the entry identities and split masks in the portable inputs. It verifies that the original scores reproduce the stored pass decisions before changing the decay planes. It saves the weighted angular comparisons and matched rotation results as `extensions/angular/results/angle_results.json`. The report script generates the two-page PDF from those numbers.

## Portable data format

- `mc_fit_inputs.npz` contains one row per simulated candidate in the template working range. `m4l` is in GeV, `weight` is the nominal sample weight, and `test` and `validation` mark the fixed folds. `entry_id` tracks the candidate, and `stat_group` groups candidates that share a simulated event.
- The three mass coefficients `A`, `B`, and `C` are $P_e^2$, $2P_e\cdot P_\mu$, and $P_\mu^2$, with $P_e$ and $P_\mu$ the sums of the electron and muon four-vectors. They reconstruct the squared mass as $s_e^2A+s_es_\mu B+s_\mu^2C$ under scale factors $s_e$ and $s_\mu$.
- `group` encodes `6 * process + category`. Process order is Higgs, continuum $ZZ$, Drell–Yan, and top pairs. Category order is 2011 $4e$, $2e2\mu$, $4\mu$, followed by the three 2012 channels in the same order.
- `data_fit_inputs.npz` stores the recorded mass, category, candidate ID, and selection masks. The Boolean arrays named `selection_B`, `selection_M18`, and so on select candidates for each fit.
