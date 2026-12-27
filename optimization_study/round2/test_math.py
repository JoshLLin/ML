"""Check primal/dual equivalence and the tissue nuisance normal equations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import round2 as r

rng=np.random.default_rng(128)
ids=pd.Index([f'x{i}' for i in range(40)])
x=pd.DataFrame(rng.normal(size=(40,25)).astype(np.float32),index=ids,columns=[f'g{i}' for i in range(25)])
c=pd.DataFrame(dict(cancer_type=['a','b','c','d']*10,data_source=['A','A','B','B']*10),index=ids)
y=pd.Series(x.g0*.5+x.g1*.8+c.cancer_type.map({'a':1.,'b':-.5,'c':0.,'d':.2})+rng.normal(scale=.1,size=40),index=ids)
bank=r.Features(x,y,c,ids[:30]);X=bank.get('all');Q=bank.transform('all',ids[30:]);C=bank.C;Cq=bank.cats(ids[30:])
checks=[]
for eta in [0.,.1,1.]:
    cfg=dict(family='DualRidge',profile='all',eta=eta,alpha=.1)
    model=r.Fitted(bank,cfg)
    K=X@X.T/X.shape[1]+eta*C@C.T;T=Q@X.T/X.shape[1]+eta*Cq@C.T
    centered=K-K.mean(0)[None,:]-K.mean(1)[:,None]+K.mean()
    query=T-K.mean(0)[None,:]-T.mean(1)[:,None]+K.mean()
    expected=y.iloc[:30].mean()+query@np.linalg.solve(centered+.1*np.eye(30),y.iloc[:30]-y.iloc[:30].mean())
    error=float(abs(model.predict(x.iloc[30:],c.iloc[30:])-expected).max())
    checks.append(dict(check='primal dual eta '+str(eta),max_error=error,passed=error<1e-9))
cfg=dict(family='TissueENet',profile='all',ratio=.3,alpha=.1,lam=5.)
model=r.Fitted(bank,cfg)
residual=bank.y-model.mean-X@model.coef-C@model.gamma
error=float(abs(C.T@residual-5*model.gamma).max())
checks.append(dict(check='tissue nuisance normal equation',max_error=error,passed=error<1e-9))
M=np.eye(len(X))-C@np.linalg.solve(C.T@C+5*np.eye(C.shape[1]),C.T)
weighted,_=bank.weighted(X,bank.y-bank.y.mean(),5.)
error=float(abs(weighted.T@weighted-X.T@M@X).max())
checks.append(dict(check='square root residualization',max_error=error,passed=error<1e-8))
assert all(q['passed'] for q in checks),checks
r.dump(Path(__file__).parent/'math_checks.json',checks)
print(json.dumps(checks))
