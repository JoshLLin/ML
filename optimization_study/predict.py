"""Inference helper for this study's own trusted checkpoints."""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import study

class StudyUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        if module=='__main__' and hasattr(study,name):
            return getattr(study,name)
        return super().find_class(module,name)

def predict(job,expression,method='SmallMLP',seed=42,ensemble=False):
    job=Path(job)
    with open(job/'fitted_models.pkl','rb') as f:models=StudyUnpickler(f).load()
    with open(job/'preprocessing.pkl','rb') as f:params=pickle.load(f)
    cfg=json.loads((job/'locked_configs.json').read_text())[method]
    p=params[cfg['selector'],cfg['k']]
    raw=expression[p['genes']].to_numpy(dtype=np.float32).astype(np.float64)
    raw=np.where(np.isnan(raw),p['median'],raw)
    scaled=((raw-p['mean'])/p['scale']).astype(np.float32)
    choices=[m for (name,s),m in models.items() if name==method and (ensemble or s==seed)]
    if not choices:
        raise ValueError('No matching model. Deterministic models use seed=-1.')
    values=np.mean([m.predict(scaled) for m in choices],axis=0)
    return pd.Series(values,index=expression.index,name=method)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--job',required=True,help='Per-drug directory containing the study checkpoints')
    p.add_argument('--expression',required=True,help='CSV or CSV.gz with model_id and gene_id columns')
    p.add_argument('--method',default='SmallMLP');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--ensemble',action='store_true');p.add_argument('--output',required=True)
    a=p.parse_args()
    frame=pd.read_csv(a.expression,index_col='model_id')
    predict(a.job,frame,a.method,a.seed,a.ensemble).to_csv(a.output)
