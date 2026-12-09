"""Try to reconstruct the archived NN0 and check against saved validation scores.

Old score thresholds are only reusable when this independent validation agrees.
The fit work on explicit tree and mass cuts does not depend on this step.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
import joblib
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor_study'))
import network_training as trainer
import study_core as core

if __name__=='__main__':
    out=ROOT/'event_cache';frame=pd.read_pickle(out/'mc.pkl')
    frame=frame.loc[frame.split.ne('test')].reset_index(drop=True)
    source=ROOT/'sources/8.13/mc_validation_for_cuts.csv.gz'
    if source.exists():
        saved=pd.read_csv(source,usecols=['entry_id','score_nn0']+core.FEATURES)
        check=frame.loc[frame.split.eq('validation'),['entry_id']+core.FEATURES].merge(saved,on='entry_id',suffixes=('_new','_old'),validate='one_to_one')
        delta=max(np.max(np.abs(check[f'{f}_new']-check[f'{f}_old'])) for f in core.FEATURES)
        if delta>1e-7:raise ValueError('Input reconstruction differs from saved validation inputs.')
        xcheck=check[[f'{f}_new' for f in core.FEATURES]].rename(columns={f'{f}_new':f for f in core.FEATURES})
    else:
        reference=np.load(ROOT/'reference_validation_scores.npz',allow_pickle=False)
        saved=pd.DataFrame({'entry_id':reference['entry_id'],'score_nn0':reference['score_nn0']})
        check=frame.loc[frame.split.eq('validation'),['entry_id']+core.FEATURES].merge(saved,on='entry_id',validate='one_to_one')
        delta=None;xcheck=check[core.FEATURES]
    if len(check)!=len(saved):raise ValueError('The original validation membership did not reproduce.')
    available=[]
    for allowed in [np.ones(len(frame),bool),frame.sel_pt.to_numpy(bool)]:
        available.extend([int((allowed&frame.split.eq('train').to_numpy()&frame.label.eq(label).to_numpy()).sum()) for label in [0,1]])
    trainer.SEED=42;trainer.MAX_EPOCHS=150;trainer.PATIENCE=15;trainer.MAX_TRAIN_PER_CLASS=min(50000,*available)
    print('Original NN0 budget',trainer.MAX_TRAIN_PER_CLASS,'per class, input max difference',delta,flush=True)
    pipeline,history,used,best_epoch=trainer.train(frame,frame.split.to_numpy())
    history.to_csv(out/'nn0_training_history.csv',index=False)
    pred=pipeline.predict_proba(xcheck)[:,1]
    diff=pred-check.score_nn0.to_numpy()
    audit={'n_validation':len(saved),'input_max_difference':delta,'score_max_difference':float(np.max(np.abs(diff))),
           'score_mean_absolute_difference':float(np.mean(np.abs(diff))),'best_epoch':int(best_epoch),
           'budget_per_class':trainer.MAX_TRAIN_PER_CLASS,'verified_against_original_scores':bool(np.max(np.abs(diff))<1e-7),
           'versions':core.versions(),'policy':'Reuse old score thresholds only if saved validation scores agree to 1e-7.'}
    joblib.dump({'pipeline':pipeline,'features':core.FEATURES,'audit':audit},out/'nn0_reconstructed.joblib')
    (out/'nn0_reconstruction_audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2),flush=True)
