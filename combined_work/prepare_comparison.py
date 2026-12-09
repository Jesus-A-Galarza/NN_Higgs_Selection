"""Score reconstructed events; evaluate frozen cuts; export portable fit arrays."""
from pathlib import Path
import json,sys,hashlib,time
import numpy as np
import pandas as pd
import joblib
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(ROOT/'combined_work/vendor_study'))
from cuts import selection_masks,baseline
from likelihood import category,fourdot,Templates,observed,objective_and_gradient
import cut_study_core as stats

def score(frame,model):
    result=frame.copy()
    scores=np.zeros(len(result))
    for first in range(0,len(result),50000):
        scores[first:first+50000]=model['pipeline'].predict_proba(result.iloc[first:first+50000][model['features']])[:,1]
    result['score_nn0']=scores
    return result

if __name__=='__main__':
    out=ROOT/'combined_results';out.mkdir(exist_ok=True)
    model=joblib.load(ROOT/'event_cache/nn0_reconstructed.joblib')
    if not model['audit']['verified_against_original_scores']:raise ValueError('NN reconstruction not verified.')
    frames={}
    for name in ['mc','data']:
        path=ROOT/f'event_cache/{name}_scored.pkl'
        f=pd.read_pickle(path) if path.exists() else score(pd.read_pickle(ROOT/f'event_cache/{name}.pkl'),model)
        if not path.exists():f.to_pickle(path)
        frames[name]=f
    mc,data=frames['mc'],frames['data']
    masks=selection_masks(mc);dmask=selection_masks(data);names=list(masks)
    rows=[]
    for split in ['train','validation','test']:
        region=mc.split.eq(split)&mc.m4l.ge(120)&mc.m4l.lt(130)&masks['B']
        sub=mc.loc[region].copy();sub['event_weight']=sub.weight
        for name in names:
            rows.append({'split':split,'selection':name,**stats.simple_metrics(sub,masks[name][region])})
    metrics=pd.DataFrame(rows);metrics['S_over_B_gain']=metrics.eff_higgs/metrics.eff_background
    metrics['S_over_sqrtB_gain']=metrics.eff_higgs/np.sqrt(metrics.eff_background)
    fraction=metrics.split.map({'train':.6,'validation':.2,'test':.2}).to_numpy()
    metrics['S_expected_window']=metrics.sumw_higgs/fraction
    metrics['B_expected_window']=metrics.sumw_background/fraction
    s,b=metrics.S_expected_window,metrics.B_expected_window
    metrics['known_B_counting_Z']=np.sqrt(2*((s+b)*np.log1p(s/b)-s))
    baseline_z=metrics.loc[metrics.selection.eq('B'),['split','known_B_counting_Z']].set_index('split').known_B_counting_Z
    metrics['known_B_counting_Z_gain']=metrics.known_B_counting_Z/metrics.split.map(baseline_z)
    metrics.to_csv(out/'cut_efficiencies.csv',index=False)
    # Paired, process-stratified resampling of complete MC identity groups.
    test=mc.split.eq('test')&mc.m4l.ge(120)&mc.m4l.lt(130)&masks['B']
    sub=mc.loc[test].copy().reset_index(drop=True);sub['event_weight']=sub.weight
    draws=stats.paired_bootstrap(sub,[masks[name][test] for name in names],2000,20261110)
    ci={}
    for k,name in enumerate(names):
        s,b=draws['signal'][:,k],draws['background'][:,k]
        ci[name]={'signal_efficiency_95':np.nanquantile(s,[.025,.975]).tolist(),
                  'background_efficiency_95':np.nanquantile(b,[.025,.975]).tolist(),
                  'S_over_B_gain_95':np.nanquantile(s/b,[.025,.975]).tolist(),
                  'S_over_sqrtB_gain_95':np.nanquantile(s/np.sqrt(b),[.025,.975]).tolist()}
    ni=names.index('N');qi=names.index('Q');mi=names.index('M18')
    ci['Q_vs_N']={'background_reduction_95':np.nanquantile(1-draws['background'][:,qi]/draws['background'][:,ni],[.025,.975]).tolist()}
    ci['M18_vs_Q']={'counting_proxy_ratio_95':np.nanquantile((draws['signal'][:,mi]/np.sqrt(draws['background'][:,mi]))/(draws['signal'][:,qi]/np.sqrt(draws['background'][:,qi])),[.025,.975]).tolist()}
    stats.write_json(out/'bootstrap_intervals.json',{'replicates':2000,'seed':20261110,'scope':'Fixed cuts, grouped MC statistical uncertainty; does not include cut-search/training/detector/model uncertainty.','intervals':ci})
    # Portable selected-event inputs, shared across selections.
    b=masks['B']&mc.m4l.gt(60).to_numpy()&mc.m4l.lt(290).to_numpy()
    p=mc.loc[b]
    pe=p[[f'Pe_{x}' for x in ['E','px','py','pz']]].to_numpy(float)
    pm=p[[f'Pmu_{x}' for x in ['E','px','py','pz']]].to_numpy(float)
    proc=p.process.map({'higgs':0,'zz':1,'dy':2,'ttbar':3}).to_numpy(np.int32)
    arrays={'A':fourdot(pe,pe),'B':2*fourdot(pe,pm),'C':fourdot(pm,pm),
        'weight':p.weight.to_numpy(float),'group':6*proc+category(p),'test':p.split.eq('test').to_numpy(),
        'validation':p.split.eq('validation').to_numpy(),'entry_id':p.entry_id.to_numpy(),'m4l':p.m4l.to_numpy(),
        'stat_group':p._stat_group.to_numpy()}
    for name in names:arrays['selection_'+name]=masks[name][b]
    np.savez_compressed(out/'mc_fit_inputs.npz',**arrays)
    d=data.loc[dmask['B']].copy();arrays={'mass':d.m4l.to_numpy(),'category':category(d),'entry_id':d.entry_id.to_numpy()}
    for name in names:arrays['selection_'+name]=dmask[name][dmask['B']]
    np.savez_compressed(out/'data_fit_inputs.npz',**arrays)
    # Fixed, identical support diagnostics before fitting all six categories.
    support=[];cutflow=[]
    for name in names:
        reg=data.m4l.ge(80)&data.m4l.lt(250)
        cutflow.append({'selection':name,'data_80_250':int((dmask[name]&reg).sum()),
                        'data_110_160':int((dmask[name]&data.m4l.ge(110)&data.m4l.lt(160)).sum()),
                        'data_120_130':int((dmask[name]&data.m4l.ge(120)&data.m4l.lt(130)).sum())})
        for fold in ['all','test']:
            mask=masks[name]&(np.ones(len(mc),bool) if fold=='all' else mc.split.eq('test').to_numpy())
            for width in [1.,2.,5.]:
                t=Templates(mc,mask,width=width);h=t([0,0,0]);n=observed(data,dmask[name],width=width)
                support.append({'selection':name,'templates':fold,'bin_width_GeV':width,
                    'observed_entries':int(n.sum()),'occupied_bins':int((n>0).sum()),
                    'unsupported_signal_plus_background_bins':int(((n>0)&(h.sum(axis=0)==0)).sum()),
                    'unsupported_background_only_bins':int(((n>0)&(h[1:].sum(axis=0)==0)).sum())})
    pd.DataFrame(support).to_csv(out/'support_audit.csv',index=False)
    pd.DataFrame(cutflow).to_csv(out/'collision_cutflow.csv',index=False)
    # Regression against the independently saved original frozen evaluation.
    saved=pd.read_csv(ROOT/'working/prior_study/test_efficiencies.csv').set_index('selection')
    new=metrics[metrics.split.eq('test')].set_index('selection')
    for name,old in [('B','paper'),('N','reference_nn0'),('Q','proposed')]:
        for col in ['eff_higgs','eff_background']:
            assert np.isclose(new.loc[name,col],saved.loc[old,col],atol=1e-12,rtol=0),(name,col)
    flow=pd.DataFrame(cutflow).set_index('selection')
    assert flow.loc['B','data_80_250']==227
    assert [flow.loc[n,'data_110_160'] for n in ['B','N','Q']]==[39,22,24]
    audit={'MC_entries':len(mc),'data_entries':len(data),'validation_entries':int(mc.split.eq('validation').sum()),
           'test_entries':int(mc.split.eq('test').sum()),'legacy_test_efficiencies_reproduced':True,
           'legacy_collision_counts_reproduced':True,'NN_validation_score_max_difference':model['audit']['score_max_difference'],
           'new_cut_rules_frozen_before_test_and_fit':True,'baseline_extension':'For the new common 80-250 GeV comparison all selections use B without m4l>100.',
           'template_policy':'Primary comparison uses held-out-test MC with weights multiplied by 5 and common 2 GeV bins. Notebook reproduction separately uses all MC and original 1 GeV bins.'}
    stats.write_json(out/'reconstruction_audit.json',audit)
    print(metrics.loc[metrics.split.eq('test'),['selection','eff_higgs','eff_background','S_over_B_gain','S_over_sqrtB_gain']].to_string(index=False),flush=True)
    print(pd.DataFrame(support).to_string(index=False),flush=True)
