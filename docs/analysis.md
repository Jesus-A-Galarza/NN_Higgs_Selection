# Analysis notes

## Event reconstruction and selection

Each candidate contains four reconstructed electrons or muons. Pair same-flavor, opposite-sign leptons into two disjoint pairs. Choose $Z_1$ as the pair nearest 91.1876 GeV among valid pairings, and assign the remaining pair to $Z_2$. The baseline requires electron $p_T>7$ GeV and $|\eta|<2.5$, muon $p_T>5$ GeV and $|\eta|<2.4$, $40<m_{Z_1}<120$ GeV, and $12<m_{Z_2}<120$ GeV.

After the common preparation and duplicate removal, the input contains 999,345 simulated candidates and 1,970 collision candidates. The fixed simulation split contains 599,607 training, 199,869 validation, and 199,869 test candidates. Candidates sharing a simulated event stay together.

The NN input has 16 components. Rank the four leptons by decreasing $p_T$ and divide each component $(E,p_x,p_y,p_z)$ by the four-lepton mass. The model uses two ReLU layers of widths 32 and 16 and a logistic output. The original training balanced the classes at 48,345 candidates each and used Adam. Thresholds and rules were fixed before the final fit comparisons.

| Code | Additional requirement after baseline |
| --- | --- |
| `B` | Baseline selection |
| `M18` | $m_{Z_2}>18$ GeV |
| `N` | NN score $>0.5026272261738225$ |
| `Q` | $m_{Z_2}>18$ GeV and NN score $>0.38973811119896207$ |
| `Tree03`, `Tree05` | Decision-tree rules in the archived JSON files |

The looser score threshold in `Q` was chosen to match Higgs retention when it was combined with the 18 GeV cut. The absolute mass threshold came from validation scans. Check the saved [analysis settings](../combined_work/frozen_plan.json), [rule definitions](../working/sfos_normalized/rules/), and [comparison records](../working/sfos_normalized/comparison/) for details.

## Spectra and significance

For each selection, build new weighted templates for Higgs, continuum $ZZ$, Drell–Yan, and top-pair backgrounds. The primary fit uses six categories from the two collision years and the $4e$, $2e2\mu$, and $4\mu$ final states. It fits 80–250 GeV in 2 GeV bins with reserved test simulation. The sample weight is $\mathcal{L}\sigma/N_\mathrm{gen}$, with a factor of five to scale the one-in-five test fold to the full exposure. The teaching samples use 2,330 and 11,580 inverse pb for 2011 and 2012.

The binned Poisson model fits a signal strength and a common background scale. The five constrained terms cover electron and muon momentum scales, electron and muon efficiencies, and Drell–Yan normalization. Observed significance uses the recorded collision counts. Expected significance uses the bin means for a nominal 125 GeV Higgs and background as the counts. Both compare the background-only fit with the fit allowing a signal. The mass interval is read at a profile deviance increase of one above the best fit.

The saved uncertainty intervals for efficiencies describe fixed-cut Monte Carlo sampling. The likelihood omits finite-template statistical nuisance parameters and keeps selected candidates fixed under scale shifts. Results from partially empty 1 GeV templates are preserved for diagnosis. The common 2 GeV binning provides background template support for the primary comparisons. Small expected gains are conditional on the chosen template model.

## Follow-up studies

**Rejected-region fit.** The lower region is the baseline with $12<m_{Z_2}\leq18$ GeV. Forty of 227 collision candidates fall in it. The joint fit uses separate templates for the lower and upper regions and shares the signal strength and background normalization. The results include pre-fit spectra, both regions' expected yields, and a comparison with the 18 GeV hard cut. [Saved outputs](../extensions/rejected_region/results/)

**Angular sensitivity.** The analysis uses the original NN cut in the held-out 120–130 GeV sample. It compares folded decay-plane angles after accounting for the four-lepton mass, both pair masses, year, and lepton channel. It also rotates one decay plane in mixed-flavor events with unique pairing, holding the masses and other decay angles fixed. Lepton polar angles show a clearer association with rejection than the folded plane angle. The plane rotation can still switch individual NN decisions. Measuring spin would require a comparison between explicit spin and parity signal hypotheses. [Study and plots](../extensions/angular/results/NN_Angular_Study.pdf)

## References

- Public CSV samples, pinned at commit `79a01456a90f5030e040ff8e0d0dcbee849b993d`. [MITJuniorLab HiggsTo4L inputs](https://github.com/hmiaozh/MITJuniorLab/tree/79a01456a90f5030e040ff8e0d0dcbee849b993d/HiggsTo4L)
- CMS Collaboration, Higgs observation. [arXiv:1207.7235](https://arxiv.org/abs/1207.7235)
- CMS Collaboration, four-lepton mass and signal properties. [arXiv:1312.5353](https://arxiv.org/abs/1312.5353)
- G. Cowan et al., likelihood-ratio and Asimov methods. [arXiv:1007.1727](https://arxiv.org/abs/1007.1727)
- Y. Gao et al., spin studies and decay-angle conventions. [arXiv:1001.3396](https://arxiv.org/abs/1001.3396)
- CMS Collaboration, spin and parity tests in the four-lepton channel. [CMS HIG-14-018](https://cms-results.web.cern.ch/cms-results/public-results/publications/HIG-14-018/)
- The combined likelihood follows the event categories and nuisance model described by Evan Zhang in the November 12 laboratory notebook entry.
