"""Verify saved round-2 coefficients reproduce recorded predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import round2 as r
from predict_round2 import predict

x,y,c=r.load()
checks=[]
for name in ['cv_01','primary']:
    sub=r.OUT/name/'1179'
    saved=pd.read_csv(sub/'predictions.csv')
    for method in ['FS-Ridge','ElasticNet','TissueENet','DualRidge','StackedBlend','UniformBlend']:
        f=saved[saved.Model==method].set_index('model_id')
        actual=predict(sub,x.loc[f.index],c.loc[f.index],method)
        error=float(abs(actual-f.pred).max())
        checks.append(dict(job=name,method=method,max_error=error,passed=error<1e-7))
assert all(row['passed'] for row in checks),checks
r.dump(Path(__file__).parent/'results/inference_verification.json',checks)
print(json.dumps(checks,indent=2))
