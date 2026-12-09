"""Frozen physical and neural selections for the combined study."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent.parent

def baseline(f):
    return f[[x for x in f if x.startswith('cut_') and x!='cut_m4l']].all(axis=1).to_numpy(bool)

def tree_mask(f,threshold):
    spec=json.loads((ROOT/f'working/sfos_normalized/rules/t_0p{int(threshold*1000):03}.json').read_text())
    keep=np.zeros(len(f),bool)
    for leaf in spec['rules_OR']:
        if leaf['class']!=1:continue
        accepted=np.ones(len(f),bool)
        for cut in leaf['conditions_AND']:
            name=cut['feature']
            if name.startswith('pt') and name.endswith('_over_m4l'):
                values=f['pt_rank'+name[2]]/f.m4l
            elif name=='mZ1_over_m4l':values=f.mZ1/f.m4l
            elif name=='mZ2_over_m4l':values=f.mZ2/f.m4l
            elif name.startswith('is_'):values=f.channel.eq(name[3:]).astype(float)
            else:values=f[name]
            values=values.fillna(spec['imputation_medians'][name]).to_numpy(np.float32)
            accepted &= values<=cut['value'] if cut['operator']=='<=' else values>cut['value']
        keep |= accepted
    return keep

def selection_masks(f,neural=True):
    b=baseline(f)
    masks={'B':b,'M18':b&f.mZ2.gt(18).to_numpy(),
           'Tree03':b&tree_mask(f,.3),'Tree05':b&tree_mask(f,.5)}
    if neural and 'score_nn0' in f:
        # Use the common notebook baseline for the 80-250 GeV comparison.
        # Removing the old m4l>100 condition leaves Higgs-window and 110-160
        # results unchanged and treats all new likelihood comparisons alike.
        masks['N']=b&f.score_nn0.gt(0.5026272261738225).to_numpy()
        masks['Q']=b&f.score_nn0.gt(0.38973811119896207).to_numpy()&f.mZ2.gt(18).to_numpy()
    return masks
