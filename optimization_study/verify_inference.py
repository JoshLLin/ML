"""Reload several saved models and compare inference with recorded heldout predictions."""
from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd
import predict
import study

HERE=Path(__file__).resolve().parent
jobs=[HERE/'results/primary/1179',HERE/'results/cv_01/1179']
genes=set()
for job in jobs:
    with open(job/'preprocessing.pkl','rb') as f:params=pickle.load(f)
    genes.update(g for p in params.values() for g in p['genes'])
genes=sorted(genes)
x=pd.read_csv(study.SOURCE/'data/expression_matrix.csv.gz',index_col='model_id',
              usecols=['model_id',*genes],dtype=dict.fromkeys(genes,np.float32))
checks=[]
for job in jobs:
    saved=pd.read_csv(job/'predictions.csv')
    for method,seed,ensemble in [('SmallMLP',42,False),('RidgeResidual',42,False),
                                  ('KernelBlend',-1,False),('SmallMLP',-2,True)]:
        label=method+' ensemble' if ensemble else method
        reference=saved[(saved.Model==label)&(saved.seed==seed)].set_index('model_id')
        values=predict.predict(job,x.loc[reference.index],method,42 if ensemble else seed,ensemble)
        error=float(np.max(abs(values-reference.pred)))
        checks.append(dict(job=job.parent.name,method=label,seed=seed,max_absolute_error=error,passed=error<1e-7))
assert all(c['passed'] for c in checks),checks
(HERE/'results/inference_verification.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks,indent=2))
