"""Export readable cut definitions together with reserved-test and fit results."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent.parent
BASELINE=("Electron pT>7 GeV and abs(eta)<2.5; muon pT>5 GeV and abs(eta)<2.4; "
          "two disjoint SFOS pairs; Z1 closest to 91.1876 GeV; "
          "40<mZ1<120 GeV and 12<mZ2<120 GeV")
EXTRA={
 'B':'None',
 'M18':'mZ2 > 18 GeV',
 'N':'score_nn0 > 0.5026272261738225',
 'Q':'score_nn0 > 0.38973811119896207 AND mZ2 > 18 GeV',
 'Tree03':('((r3 <= 0.09319930523633957 AND z1 <= 0.8170892298221588 AND d12 <= 2.8250627517700195) '
           'OR (r3 > 0.09319930523633957 AND (d14 <= 2.2791632413864136 OR d13 <= 2.078874111175537)))'),
 'Tree05':('((d13 <= 1.9831712245941162 AND r3 > 0.09597654268145561 AND r1 > 0.33048439025878906) '
           'OR (d13 > 1.9831712245941162 AND d14 <= 2.0546048879623413 AND r1 > 0.3106224834918976))')
}
def main():
    data = ROOT / 'combined_results'
    metrics=pd.read_csv(data/'cut_efficiencies.csv').query("split=='test'").set_index('selection')
    fits={f['selection']:f for f in json.loads((data/'fit_summary.json').read_text())}
    ci=json.loads((data/'bootstrap_intervals.json').read_text())['intervals']
    rows=[]
    for name in ['B','M18','N','Q','Tree03','Tree05']:
        m=metrics.loc[name];f=fits[name];row={
          'selection':name,'baseline_requirements':BASELINE,'additional_cut':EXTRA[name],
          'efficiency_mass_window_GeV':'120 <= m4l < 130','efficiency_denominator':'Baseline B, same test fold',
          'signal_retained_percent':100*m.eff_higgs,'background_retained_percent':100*m.eff_background,
          'background_rejected_percent':100*(1-m.eff_background),
          'S_over_B_gain':m.S_over_B_gain,'S_over_sqrtB_proxy_gain':m.S_over_sqrtB_gain,
          'known_background_Poisson_count_Z':m.known_B_counting_Z,
          'known_background_Poisson_count_Z_gain':m.known_B_counting_Z_gain,
          'expected_signal_window_full_luminosity':m.S_expected_window,
          'expected_background_window_full_luminosity':m.B_expected_window,
          'nominal_expected_fit_ZA':f['Asimov_Z'],
          'nominal_expected_fit_ZA_gain':f['Asimov_Z']/fits['B']['Asimov_Z'],
          'fit_mass_GeV':f['mass_GeV'],'fit_mass_q_le_1_low_GeV':f['mass_68_low'],
          'fit_mass_q_le_1_high_GeV':f['mass_68_high'],
          'fit_signal_strength':f['strength'],'fit_strength_q_le_1_low':f['strength_68_low'],
          'fit_strength_q_le_1_high':f['strength_68_high'],'data_entries_fit_range':f['n_observed'],
          'fit_range_GeV':'80 <= m4l < 250','fit_bin_width_GeV':2,
          'fit_templates':'Reserved test MC, weights multiplied by 5',
          'uncertainty_scope':'Fixed-cut grouped MC bootstrap only; conditional likelihood profiles; no finite-MC likelihood nuisance',
          'recommendation':{'B':'Reference','M18':'Primary transparent candidate, modest nominal expected gain',
              'N':'Neural reference','Q':'Higher S/B comparator; extra rejection vs N not established at 95%',
              'Tree03':'Interpretable NN rule, no expected sensitivity improvement',
              'Tree05':'Stricter diagnostic, sensitivity decreases'}[name]}
        for source,stem,scale in [('signal_efficiency_95','signal_retained_percent',100),
                                  ('background_efficiency_95','background_retained_percent',100),
                                  ('S_over_B_gain_95','S_over_B_gain',1),
                                  ('S_over_sqrtB_gain_95','S_over_sqrtB_proxy_gain',1)]:
            for end,value in zip(['95_low','95_high'],ci[name][source]):row[stem+'_'+end]=scale*value
        rows.append(row)
    table=pd.DataFrame(rows)
    table.to_csv(data/'Proposed_Cuts_and_Results.csv',index=False,float_format='%.12g')
    spec={'baseline':BASELINE,'feature_definitions':
          'Leptons ranked by decreasing pT; r_i=pT_i/m4l; z1=mZ1/m4l; d_ij=DeltaR_ij. Tree engineered features use float32 with archived median imputation.',
          'exact_executable_rules':'combined_work/cuts.py and working/sfos_normalized/rules/t_0p300.json, t_0p500.json',
          'additional_selections':EXTRA,'results':rows}
    (data/'proposed_cuts_and_results.json').write_text(json.dumps(spec,indent=2,allow_nan=False)+'\n')
    print(table[['selection','signal_retained_percent','background_rejected_percent','S_over_B_gain','nominal_expected_fit_ZA_gain']].to_string(index=False))
if __name__=='__main__':main()
