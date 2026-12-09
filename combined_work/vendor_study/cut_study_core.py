"""Physics features, finite rule search, and grouped statistics for fixed NN scores."""
from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_SPECS = {
    "pt1_over_m4l": {"directions": [">"], "quantum": .01},
    "pt3_over_m4l": {"directions": [">"], "quantum": .005},
    "pt4_over_m4l": {"directions": [">"], "quantum": .005},
    "mZ1_over_m4l": {"directions": [">", "<="], "quantum": .01},
    "mZ2_over_m4l": {"directions": [">", "<="], "quantum": .01},
    "dR_rank13": {"directions": ["<="], "quantum": .1},
    "dR_rank14": {"directions": ["<="], "quantum": .1},
    "dR_min": {"directions": ["<="], "quantum": .05},
    "rest_energy_min_over_m4l": {"directions": [">", "<="], "quantum": .005},
    "rest_energy_max_over_m4l": {"directions": [">", "<="], "quantum": .005},
}
RETAIN_FRACTIONS = [.82, .85, .88, .90, .92, .94, .96, .98]
SPLIT_SEED = 20261109
PRIMARY_TARGET = .8


def clean(value):
    if isinstance(value, dict): return {str(k): clean(v) for k,v in value.items()}
    if isinstance(value, (tuple, list)): return [clean(v) for v in value]
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    if isinstance(value, Path): return str(value)
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(clean(value), indent=2, ensure_ascii=False,
                                   allow_nan=False)+"\n", encoding="utf-8")


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def add_features(frame):
    f=frame.copy()
    if not f.m4l.gt(0).all():raise ValueError("All event masses must be positive.")
    for k in range(1,5):f[f'pt{k}_over_m4l']=f[f'pt_rank{k}']/f.m4l
    f['mZ1_over_m4l']=f.mZ1/f.m4l
    f['mZ2_over_m4l']=f.mZ2/f.m4l
    dr=[f'dR_rank{i}{j}' for i in range(1,5) for j in range(i+1,5)]
    f['dR_min']=f[dr].min(axis=1)
    p4=np.stack([f[[f'{c}_over_m_rank{k}' for c in ('E','px','py','pz')]].to_numpy(float)
                 for k in range(1,5)],axis=1)
    total=p4.sum(axis=1)
    norm=total[:,0]**2-np.sum(total[:,1:]**2,axis=1)
    if not np.allclose(norm,1,rtol=1e-7,atol=1e-7):
        raise ValueError("Normalized four-vectors do not sum to a unit-mass system.")
    # E_i* / m = (P . p_i)/m^2, using the (+---) metric.
    rest=total[:,None,0]*p4[:,:,0]-np.sum(total[:,None,1:]*p4[:,:,1:],axis=2)
    if not np.isfinite(rest).all() or (rest < -1e-7).any():
        raise ValueError("Invalid rest-frame energy fractions.")
    if not np.allclose(rest.sum(axis=1),1,rtol=1e-7,atol=1e-7):
        raise ValueError("Rest-frame energy fractions do not sum to one.")
    f['rest_energy_min_over_m4l']=rest.min(axis=1)
    f['rest_energy_max_over_m4l']=rest.max(axis=1)
    for k in range(1,5):f[f'rest_energy_rank{k}_over_m4l']=rest[:,k-1]
    if not np.isfinite(f[list(FEATURE_SPECS)].to_numpy()).all():
        raise ValueError("Candidate cut features must be finite.")
    return f


def internal_split(frame, seed=SPLIT_SEED):
    table=frame[['sample','_stat_group']].drop_duplicates().sort_values(['sample','_stat_group'])
    rng=np.random.default_rng(seed)
    search_groups=set()
    for sample, part in table.groupby('sample',sort=True):
        groups=part._stat_group.to_numpy().copy()
        rng.shuffle(groups)
        search_groups.update(groups[:len(groups)//2])
    result=np.where(frame._stat_group.isin(search_groups),'search','internal_check')
    return result


def paper_mask(frame):
    pid=np.abs(frame[[f'absPID_rank{k}' for k in range(1,5)]].to_numpy(float))
    pt=frame[[f'pt_rank{k}' for k in range(1,5)]].to_numpy(float)
    eta=np.abs(frame[[f'eta_rank{k}' for k in range(1,5)]].to_numpy(float))
    e=pid==11;mu=pid==13
    return (((~e)|(pt>7)).all(axis=1)&((~mu)|(pt>5)).all(axis=1)
            &((~e)|(eta<2.5)).all(axis=1)&((~mu)|(eta<2.4)).all(axis=1)
            &frame.has_sfos_pairing.to_numpy(bool)&frame.mZ1.gt(40).to_numpy()
            &frame.mZ1.lt(120).to_numpy()&frame.mZ2.gt(12).to_numpy()
            &frame.mZ2.lt(120).to_numpy()&frame.m4l.gt(100).to_numpy())


def physical_mask(frame, conditions):
    mask=np.ones(len(frame),bool)
    for item in conditions:
        x=frame[item['feature']].to_numpy(float);c=item['value']
        if item['operator']=='>':mask&=x>c
        elif item['operator']=='<=':mask&=x<=c
        else:raise ValueError("Unknown physical-cut operator.")
    return mask


def selection(frame, spec, include_paper=True):
    mask=frame.sel_paper.to_numpy(bool).copy() if include_paper else np.ones(len(frame),bool)
    mask &= physical_mask(frame,spec.get('conditions_AND',[]))
    score=spec.get('score_column')
    threshold=spec.get('threshold')
    if score is not None and threshold is not None:
        mask &= frame[score].to_numpy(float)>threshold
    return mask


def weighted_quantile(x,w,q):
    order=np.argsort(x,kind='stable');x=np.asarray(x)[order];w=np.asarray(w)[order]
    return x[min(np.searchsorted(np.cumsum(w),q*w.sum(),side='left'),len(x)-1)]


def match_score(frame, eligible, target, score_column='score_nn0'):
    signal=frame.label.eq(1).to_numpy();w=frame.event_weight.to_numpy(float)
    need=target*w[signal].sum();selected=signal&eligible
    if w[selected].sum()+1e-12<need:return None
    score=frame[score_column].to_numpy(float)
    order=np.flatnonzero(selected);order=order[np.argsort(-score[order],kind='stable')]
    pos=min(np.searchsorted(np.cumsum(w[order]),need,side='left'),len(order)-1)
    return float(np.nextafter(score[order[pos]],-np.inf))


def simple_metrics(frame, mask):
    w=frame.event_weight.to_numpy(float);signal=frame.label.eq(1).to_numpy()
    result={}
    scopes={'higgs':signal,'background':~signal,'zz':frame.process.eq('zz').to_numpy(),
            'dy':frame.process.eq('dy').to_numpy(),'ttbar':frame.process.eq('ttbar').to_numpy()}
    for name,base in scopes.items():
        total=w[base].sum();passed=base&mask
        weights=frame.loc[passed].groupby('_stat_group').event_weight.sum().to_numpy()
        variance=float(np.sum(weights**2))
        result[f'eff_{name}']=float(w[passed].sum()/total) if total>0 else np.nan
        result[f'sumw_{name}']=float(w[passed].sum())
        result[f'entries_{name}']=int(passed.sum())
        result[f'groups_{name}']=len(weights)
        result[f'neff_{name}']=float(w[passed].sum()**2/variance) if variance>0 else 0.
    return result


def fit_candidate(frame, conditions, target=PRIMARY_TARGET, score_column='score_nn0'):
    eligible=physical_mask(frame,conditions)
    threshold=match_score(frame,eligible,target,score_column)
    if threshold is None:return None
    mask=eligible&(frame[score_column].to_numpy(float)>threshold)
    result={'conditions_AND':conditions,'score_column':score_column,'threshold':threshold,
            'target_signal_retention_relative_to_paper':target,**simple_metrics(frame,mask)}
    if result['groups_background']<50 or result['neff_background']<25:return None
    return result


def search(frame,target=PRIMARY_TARGET,specifications=None):
    signal=frame.label.eq(1).to_numpy();w=frame.event_weight.to_numpy(float)
    baseline=fit_candidate(frame,[],target)
    trials=[]
    for name,spec in (FEATURE_SPECS if specifications is None else specifications).items():
        x=frame[name].to_numpy(float)
        for direction in spec['directions']:
            values=set()
            for retention in RETAIN_FRACTIONS:
                quantile=1-retention if direction=='>' else retention
                raw=weighted_quantile(x[signal],w[signal],quantile)
                value=float(np.round(np.round(raw/spec['quantum'])*spec['quantum'],8))
                values.add(value)
            for value in sorted(values):
                record=fit_candidate(frame,[{'feature':name,'operator':direction,'value':value}],target)
                if record is not None:trials.append(record)
    trials.sort(key=lambda r:(r['eff_background'],len(r['conditions_AND']),str(r['conditions_AND'])))
    best_single=trials[0] if trials else baseline
    per_feature={}
    for trial in trials:
        feature=trial['conditions_AND'][0]['feature']
        if len(per_feature.setdefault(feature,[]))<2:per_feature[feature].append(trial)
    pairs=[]
    for first_name,second_name in combinations(per_feature,2):
        for first in per_feature[first_name]:
            for second in per_feature[second_name]:
                conditions=first['conditions_AND']+second['conditions_AND']
                record=fit_candidate(frame,conditions,target)
                if record is not None:pairs.append(record)
    pairs.sort(key=lambda r:(r['eff_background'],str(r['conditions_AND'])))
    best_pair=pairs[0] if pairs else best_single
    primary=best_single if best_single['eff_background']<baseline['eff_background'] else baseline
    # A second physical condition requires at least 5% extra background reduction.
    if best_pair['eff_background']<.95*primary['eff_background']:primary=best_pair
    return {'reference_nn0':baseline,'best_single':best_single,'best_pair':best_pair,
            'primary':primary,'single_trials':trials,'pair_trials':pairs}


def paired_bootstrap(frame,masks,repetitions=1500,seed=7235):
    rng=np.random.default_rng(seed)
    labels=frame.label.to_numpy(int);weights=frame.event_weight.to_numpy(float)
    signal=np.zeros((repetitions,len(masks)));background=signal.copy()
    signal_total=np.zeros(repetitions);background_total=signal_total.copy()
    for (_,label),part in frame.groupby(['sample','label'],sort=True):
        ix=part.index.to_numpy();groups=part._stat_group.to_numpy()
        _,inverse=np.unique(groups,return_inverse=True);n=inverse.max()+1
        contributions=np.zeros((n,len(masks)+1))
        contributions[:,0]=np.bincount(inverse,weights=weights[ix],minlength=n)
        for k,mask in enumerate(masks):
            contributions[:,k+1]=np.bincount(inverse,weights=weights[ix]*mask[ix],minlength=n)
        counts=rng.multinomial(n,np.full(n,1/n),size=repetitions)
        sums=counts@contributions
        if label:
            signal_total+=sums[:,0];signal+=sums[:,1:]
        else:
            background_total+=sums[:,0];background+=sums[:,1:]
    return {'signal':signal/signal_total[:,None],'background':background/background_total[:,None]}


def interval(x,level=.68):
    x=np.asarray(x);x=x[np.isfinite(x)]
    return np.quantile(x,[(1-level)/2,1-(1-level)/2]).tolist() if len(x) else [None,None]


def histogram(frame,mask,bins):
    x=frame.m4l.to_numpy(float);w=frame.event_weight.to_numpy(float)
    mask=np.asarray(mask,bool)&np.isfinite(x)&(x>=bins[0])&(x<bins[-1])
    content=np.histogram(x[mask],bins,weights=w[mask])[0]
    table=pd.DataFrame({'group':frame._stat_group.to_numpy()[mask],
                        'bin':np.searchsorted(bins,x[mask],side='right')-1,'weight':w[mask]})
    table=table[(table.bin>=0)&(table.bin<len(bins)-1)]
    sums=table.groupby(['group','bin']).weight.sum().reset_index()
    var=np.bincount(sums['bin'].to_numpy(int),weights=sums.weight.to_numpy()**2,minlength=len(bins)-1)
    return content,var
