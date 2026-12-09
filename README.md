# Higgs to four leptons

**MIT 8.13 Junior Lab**  
Jesus A. Galarza and Evan Zhang

This study compares event selections for $H\to ZZ^*\to 4\ell$ using the MIT Junior Lab collider data and simulated samples. A neural network scores the four-lepton candidates. A binned mass fit evaluates the selections using the same signal and background model for each comparison.

## Main results

| Selection | Higgs retained | Background retained | Expected local $Z$ at 125 GeV |
| --- | ---: | ---: | ---: |
| Baseline | 100.00% | 100.00% | 3.667 |
| Baseline + $m_{Z_2}>18$ GeV | 87.64% | 66.23% | 3.762 |
| Baseline + NN score cut | 79.00% | 53.09% | 3.588 |
| Baseline + $m_{Z_2}>18$ GeV + retuned NN score cut | 78.65% | 51.46% | 3.673 |

Retentions use weighted test simulation and the baseline as the denominator in $120\leq m_{4\ell}<130$ GeV. The expected significance comes from a fit over 80–250 GeV in 2 GeV bins. The simple 18 GeV cut gave a 2.61% increase in nominal expected significance over the baseline.

In a follow-up, fitting both sides of 18 GeV as separate categories gave an expected significance of 3.868, compared with 3.762 when the lower-mass candidates were discarded. The angular study found that changing the decay-plane angle could switch individual NN decisions. Average rejection showed clearer dependence on the lepton polar angles than on the plane angle. [Rejected-region results](extensions/rejected_region/results/test_2GeV/results.json) and [angular study](extensions/angular/results/NN_Angular_Study.pdf).

## Repository guide

| Path | Contents |
| --- | --- |
| [`combined_work/`](combined_work/) | Input download, event reconstruction, NN scoring, selection evaluation, likelihood, and figures |
| [`combined_results/`](combined_results/) | Saved efficiencies, fit inputs, fit results, uncertainty calculations, and plots |
| [`event_cache/`](event_cache/) | Archived NN checkpoint and reconstruction records |
| [`working/`](working/) | Original selection settings, rule definitions, and reference comparisons |
| [`extensions/`](extensions/) | Code and results for the rejected-region and angular studies |
| [`presentations/`](presentations/) | Main slide deck in PowerPoint and PDF, plus the rejected-region addendum |
| [`data/public_inputs.json`](data/public_inputs.json) | Pinned public data URLs and SHA-256 checksums |
| [`reports/`](reports/) | Home for the final summary paper |

The [cut and result table](combined_results/Proposed_Cuts_and_Results.csv) records the exact selections. The [analysis notes](docs/analysis.md) describe the event selection, fit, and interpretation of the results.

## Quick start

Use Python 3.12. From this directory, install the pinned dependencies and check the supplied fit inputs and results.

```bash
python -m pip install -r requirements.txt
python combined_work/verify_saved_results.py
```

The verification uses the bundled fit arrays. The [reproduction guide](docs/reproducing.md) gives commands for rebuilding the event samples, fits, plots, and both follow-ups from the original public inputs.

## Put this project on GitHub

Extract the ZIP, create an empty GitHub repository, and open a terminal in the extracted folder containing this README. Replace `YOUR_USERNAME` and the repository name in the URL as needed.

```bash
git init -b main
git add .
git commit -m "Add Higgs to four leptons analysis"
git remote add origin https://github.com/YOUR_USERNAME/higgs-to-four-leptons.git
git push -u origin main
```

This uploads the individual files so GitHub can display the README, plots, and code. GitHub Desktop can also publish the extracted directory as a repository. [GitHub instructions for adding files](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)

Add the finished paper later as `reports/final_summary.pdf`. See [`reports/README.md`](reports/README.md).
