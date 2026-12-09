"""Reconstruct events from verified public CSVs using the supplied SFOS code.

Keeps compact arrays for repeated cut/fit work. Exact duplicates follow the
original study policy, with candidates sharing an MC identity kept together.
"""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor_study'))
import physics_inputs as physics
import study_core as core
from prepare_study import fixed_split

def reconstruct(folder):
    cfg=json.loads((ROOT/'working/sfos_normalized/run_config.json').read_text())
    tables=[];audit=[];seen_data={};next_entry=0
    weights=pd.read_csv(ROOT/'working/sfos_normalized/sample_weight_audit.csv').set_index('sample').weight
    for path in sorted((ROOT/'raw_input'/folder).glob('*.csv')):
        raw=pd.read_csv(path,dtype={'Run':str,'Event':str},float_precision='round_trip')
        selected,flow=physics.prepare_sample(path,folder,raw,0)
        selected=core.add_cuts(selected,cfg)
        selected['event_weight']=1.
        content=pd.util.hash_pandas_object(selected[physics.LEPTON_COLUMNS+['event_weight']].astype(np.float64),index=False).to_numpy(np.uint64)
        seen_mc=set();keep=[]
        for (run,event),digest,year in zip(selected[['Run','Event']].astype(str).to_numpy(),content,selected.year):
            if folder=='MC':
                key=(run,event,int(digest));good=key not in seen_mc
                seen_mc.add(key)
            else:
                key=(int(year),run,event);good=key not in seen_data
                if not good and seen_data[key]!=int(digest):raise ValueError('Multiple distinct data candidates')
                seen_data[key]=int(digest)
            keep.append(good)
        selected=selected.loc[keep].copy()
        selected['entry_id']=np.arange(next_entry,next_entry+len(selected));next_entry+=len(selected)
        selected['weight']=selected['sample'].map(weights) if folder=='MC' else 1.
        # Separate flavour sums give the exact momentum-scale mass response.
        pid=np.abs(selected[[f'PID{i}' for i in range(1,5)]].to_numpy())
        for flav,ident in [('e',11),('mu',13)]:
            for comp in ['E','px','py','pz']:
                v=selected[[f'{comp}{i}' for i in range(1,5)]].to_numpy()
                selected[f'P{flav}_{comp}']=(v*(pid==ident)).sum(axis=1)
        cols=['entry_id','sample','Run','Event','source_row','year','channel','process','label','m4l','mZ1','mZ2','weight','sel_pt','sel_paper','has_sfos_pairing']
        cols+=core.FEATURES+[f'cut_{k}' for k in core.CUTS]
        cols+=[f'{x}_rank{k}' for k in range(1,5) for x in ['pt','eta','phi','absPID']]
        cols+=[f'dR_rank{i}{j}' for i in range(1,5) for j in range(i+1,5)]
        cols+=[f'P{flav}_{comp}' for flav in ['e','mu'] for comp in ['E','px','py','pz']]
        tables.append(selected[cols])
        audit.append({'sample':path.stem,'raw':len(raw),'retained':len(selected),'flow':flow})
        print(folder,path.stem,len(raw),len(selected),flush=True)
    frame=pd.concat(tables,ignore_index=True)
    if folder=='MC':
        print('Assigning original group partitions...',flush=True)
        group,split=fixed_split(frame,42)
        frame['_stat_group']=group;frame['split']=split
    else:
        frame['_stat_group']=np.arange(len(frame));frame['split']='collision'
    return frame,audit

if __name__=='__main__':
    out=ROOT/'event_cache';out.mkdir(exist_ok=True)
    audit={}
    for folder in ['MC','data']:
        path=out/(folder.lower()+'.pkl')
        if path.exists():print('Reusing',path,flush=True);continue
        frame,a=reconstruct(folder)
        frame.to_pickle(path);audit[folder]=a
        print('Saved',path,len(frame),frame.groupby(['split','process']).size().to_dict(),flush=True)
    (out/'preparation_audit.json').write_text(json.dumps(audit,indent=2))
