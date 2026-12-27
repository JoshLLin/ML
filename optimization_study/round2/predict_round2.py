"""Load this experiment's trusted coefficients and predict with optional metadata."""
from pathlib import Path
import argparse
import json
import pickle
import numpy as np
import pandas as pd
import round2 as r

class Reader(pickle.Unpickler):
    def find_class(self,module,name):
        if module=='__main__' and name=='Fitted':return r.Fitted
        return super().find_class(module,name)

def predict(job,x,c,method='StackedBlend'):
    job=Path(job)
    with open(job/'models.pkl','rb') as f:models=Reader(f).load()
    cfg=json.loads((job/'locked_configs.json').read_text())
    x=x.astype(np.float32)
    c=c.loc[x.index,['cancer_type','data_source']].fillna('Unknown')
    if method in models:values=models[method].predict(x,c)
    else:
        selection=cfg[method]
        values=np.column_stack([models[name].predict(x,c) for name in selection['models']])@np.asarray(selection['weights'])
    return pd.Series(values,index=x.index,name=method)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    parser.add_argument('--expression',required=True);parser.add_argument('--metadata',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--method',default='StackedBlend')
    a=parser.parse_args()
    genes=pd.read_csv(a.expression,nrows=0).columns.drop('model_id')
    x=pd.read_csv(a.expression,index_col='model_id',dtype=dict.fromkeys(genes,np.float32))
    c=pd.read_csv(a.metadata,index_col='model_id')
    predict(a.job,x,c,a.method).to_csv(a.output)
