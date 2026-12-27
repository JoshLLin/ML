"""Round 2: fold-local sparse regression, tissue covariates, and convex stacking."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import argparse
import json
import pickle
import hashlib
import time
from datetime import datetime,timezone
import warnings
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import minimize
from sklearn.feature_selection import SelectKBest,SelectPercentile,VarianceThreshold,f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge,enet_path
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.model_selection import KFold,RepeatedKFold,train_test_split
from sklearn.exceptions import ConvergenceWarning

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent/'latest_d3d7086'
if not ROOT.exists():ROOT=HERE.parent.parent
OUT=HERE/'results';OUT.mkdir(exist_ok=True)
DRUGS=[1179,1054,1047,1003,1005,1060]

def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def score(y,p):return dict(RMSE=float(np.sqrt(mean_squared_error(y,p))),MAE=float(mean_absolute_error(y,p)),R2=float(r2_score(y,p)))

def load():
    genes=pd.read_csv(ROOT/'data/gene_metadata.csv').gene_id
    x=pd.read_csv(ROOT/'data/expression_matrix.csv.gz',index_col='model_id',dtype=dict.fromkeys(genes,np.float32)).sort_index()
    y=pd.read_csv(ROOT/'data/drug_response.csv',index_col='model_id',usecols=['model_id']+[f'DRUG_{d}' for d in DRUGS]).loc[x.index]
    y.columns=[int(c[5:]) for c in y.columns]
    c=pd.read_csv(ROOT/'data/cell_metadata.csv',index_col='model_id').loc[x.index,['cancer_type','data_source']].fillna('Unknown')
    return x,y,c

class Features:
    def __init__(self,x,y,c,ids):
        self.x=x;self.c=c;self.ids=pd.Index(ids);self.y=y.loc[ids].to_numpy(dtype=float)
        raw=x.loc[ids]
        keep=raw.columns[raw.isna().mean()<=.2]
        imp=SimpleImputer(strategy='median');filled=imp.fit_transform(raw[keep])
        vt=VarianceThreshold(0);self.clean=vt.fit_transform(filled)
        self.genes=keep[vt.get_support()];self.median=imp.statistics_[vt.get_support()]
        self.f=f_regression(self.clean,self.y)[0];self.v=self.clean.astype(float).var(0,ddof=1)
        self.cache={};self.params={}
        self.encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=float).fit(c.loc[ids])
        cats=self.encoder.transform(c.loc[ids]);self.cmean=cats.mean(0);self.C=cats-self.cmean
        vals,vecs=eigh(self.C.T@self.C,check_finite=False)
        keep=vals>1e-9
        self.s=vals[keep];self.U=(self.C@vecs[:,keep])/np.sqrt(self.s)[None,:]
    def get(self,profile):
        if profile not in self.cache:
            if profile=='pct3':mask=SelectPercentile(f_regression,percentile=3).fit(self.clean,self.y).get_support()
            elif profile=='all':mask=np.ones(len(self.genes),bool)
            elif profile.startswith('f'):
                k=int(profile[1:]);mask=SelectKBest(f_regression,k=min(k,len(self.genes))).fit(self.clean,self.y).get_support()
            elif profile.startswith('h'):
                mask=np.zeros(len(self.genes),bool);mask[np.argsort(self.v,kind='mergesort')[-min(int(profile[1:]),len(self.v)):]]=True
            else:raise ValueError(profile)
            scale=StandardScaler().fit(self.clean[:,mask])
            p=dict(genes=self.genes[mask].tolist(),median=self.median[mask],mean=scale.mean_,scale=scale.scale_)
            self.params[profile]=p
            self.cache[profile]=np.asfortranarray((self.clean[:,mask].astype(float)-p['mean'])/p['scale'])
        return self.cache[profile]
    def transform(self,profile,ids):
        self.get(profile);p=self.params[profile]
        raw=self.x.loc[ids,p['genes']].to_numpy(dtype=float)
        raw=np.where(np.isnan(raw),p['median'],raw)
        return (raw-p['mean'])/p['scale']
    def cats(self,ids):return self.encoder.transform(self.c.loc[ids])-self.cmean
    def weighted(self,X,y,lam):
        q=1-np.sqrt(lam/(self.s+lam))
        return np.asfortranarray(X-self.U@(q[:,None]*(self.U.T@X))),y-self.U@(q*(self.U.T@y))

def key(family,**cfg):return json.dumps(dict(family=family,**cfg),sort_keys=True)

def path_predictions(bank,profile,ratios,alphas,query_ids,lam=None):
    X=bank.get(profile);Xq=bank.transform(profile,query_ids)
    mean=bank.y.mean();yc=bank.y-mean
    if lam is not None:xf,yf=bank.weighted(X,yc,lam)
    else:xf,yf=X,yc
    Cq=bank.cats(query_ids)
    results={}
    for ratio in ratios:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',ConvergenceWarning)
            a,coefs,gaps,iters=enet_path(xf,yf,l1_ratio=ratio,alphas=alphas,max_iter=50000,tol=1e-3,return_n_iter=True,precompute=False)
        for j,alpha in enumerate(a):
            valid=gaps[j]<=1.2e-3*np.dot(yf,yf)/len(yf)
            cfg=dict(profile=profile,alpha=float(alpha),ratio=ratio)
            family='TissueENet' if lam is not None else 'ElasticNet' if profile=='pct3' else 'SparseENet'
            if lam is not None:
                cfg['lam']=lam
                gamma=np.linalg.solve(bank.C.T@bank.C+lam*np.eye(bank.C.shape[1]),bank.C.T@(yc-X@coefs[:,j]))
                pred=mean+Xq@coefs[:,j]+Cq@gamma
            else:pred=mean+Xq@coefs[:,j]
            results[key(family,**cfg)]=(pred,valid,int(iters[j]))
    return results

def dual_predictions(bank,profile,query_ids):
    X=bank.get(profile);Xq=bank.transform(profile,query_ids)
    G=X@X.T/X.shape[1];Gq=Xq@X.T/X.shape[1]
    H=bank.C@bank.C.T;Hq=bank.cats(query_ids)@bank.C.T
    y=bank.y-bank.y.mean();result={}
    for eta in (0.,.1,1.):
        K=G+eta*H;Kq=Gq+eta*Hq
        col=K.mean(0);grand=K.mean()
        K=K-col[None,:]-K.mean(1)[:,None]+grand
        Kq=Kq-col[None,:]-Kq.mean(1)[:,None]+grand
        vals,vecs=eigh(K,check_finite=False);vals=np.maximum(vals,0)
        projection=vecs.T@y
        for alpha in (.001,.01,.1,1.):
            pred=bank.y.mean()+Kq@(vecs@(projection/(vals+alpha)))
            result[key('DualRidge',profile=profile,eta=eta,alpha=alpha)]=(pred,True,0)
    return result

def candidates(bank,query_ids):
    out=path_predictions(bank,'pct3',(.1,.3,.5),(1.,.5,.2,.1),query_ids)
    for p in ['f200','f1000','f3000']:
        out.update(path_predictions(bank,p,(.1,.5,.9),(1.,.5,.2,.1,.03),query_ids))
    for lam in [5.,50.]:out.update(path_predictions(bank,'f1000',(.1,.3,.5),(1.,.5,.2,.1),query_ids,lam))
    for p in ['f3000','h10000','all']:out.update(dual_predictions(bank,p,query_ids))
    return out

class Fitted:
    def __init__(self,bank,cfg):
        self.cfg=cfg;self.mean=bank.y.mean();self.encoder=bank.encoder;self.cmean=bank.cmean
        X=bank.get(cfg['profile']);self.params=bank.params[cfg['profile']]
        family=cfg['family'];yc=bank.y-self.mean
        if family=='FS-Ridge':
            self.coef=Ridge(alpha=1000.,fit_intercept=False).fit(X,yc).coef_;self.gamma=None
        elif family=='DualRidge':
            K=X@X.T/X.shape[1]+cfg['eta']*(bank.C@bank.C.T)
            col=K.mean(0);grand=K.mean()
            K=K-col[None,:]-K.mean(1)[:,None]+grand
            dual=np.linalg.solve(K+cfg['alpha']*np.eye(len(K)),yc)
            adjusted=dual-dual.sum()/len(dual)
            self.coef=X.T@adjusted/X.shape[1]
            self.gamma=cfg['eta']*(bank.C.T@adjusted)
            self.mean=self.mean-col@dual+grand*dual.sum()
        else:
            lam=cfg.get('lam')
            xf,yf=bank.weighted(X,yc,lam) if lam is not None else (X,yc)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',ConvergenceWarning)
                _,coefs,gaps=enet_path(xf,yf,l1_ratio=cfg['ratio'],alphas=[cfg['alpha']],max_iter=50000,tol=1e-3,precompute=False)
            if gaps[0]>1.2e-3*np.dot(yf,yf)/len(yf):raise RuntimeError('Final sparse fit did not converge')
            self.coef=coefs[:,0]
            self.gamma=None if lam is None else np.linalg.solve(bank.C.T@bank.C+lam*np.eye(bank.C.shape[1]),bank.C.T@(yc-X@self.coef))
    def predict(self,x,c):
        p=self.params
        raw=x[p['genes']].to_numpy(dtype=float);raw=np.where(np.isnan(raw),p['median'],raw)
        X=(raw-p['mean'])/p['scale']
        C=self.encoder.transform(c)-self.cmean
        return self.mean+X@self.coef+(0 if self.gamma is None else C@self.gamma)

def run_drug(x,y,c,train,heldout,drug,path,fold_seed):
    path.mkdir(parents=True,exist_ok=True)
    if (path/'complete.json').exists():
        saved=json.loads((path/'complete.json').read_text())
        required=('locked_configs.json','models.pkl','metrics.csv','predictions.csv','inner_search.csv','inner_oof.csv')
        if all((path/f).exists() for f in required) and digest(path/'locked_configs.json')==saved['locked_sha'] and digest(path/'models.pkl')==saved['weights_sha']:
            return
    t=time.perf_counter();tr=y.loc[train,drug].dropna().index;te=y.loc[heldout,drug].dropna().index
    assert tr.intersection(te).empty
    splitter=KFold(3,shuffle=True,random_state=fold_seed)
    oof={};valid={};search=[]
    for fold,(fi,vi) in enumerate(splitter.split(tr)):
        bank=Features(x,y[drug],c,tr[fi])
        result=candidates(bank,tr[vi])
        for name,(pred,ok,iters) in result.items():
            if name not in oof:oof[name]=np.full(len(tr),np.nan);valid[name]=True
            oof[name][vi]=pred;valid[name]&=ok
            search.append(dict(inner_fold=fold+1,config=name,RMSE=score(y.loc[tr[vi],drug],pred)['RMSE'],converged=ok,n_iter=iters))
    choices={}
    for family in ['ElasticNet','SparseENet','TissueENet','DualRidge']:
        options=[(score(y.loc[tr,drug],p)['RMSE'],name) for name,p in oof.items() if json.loads(name)['family']==family and valid[name]]
        assert options,family
        choices[family]=json.loads(min(options)[1])
    order=['ElasticNet','SparseENet','TissueENet','DualRidge']
    Z=np.column_stack([oof[json.dumps(choices[m],sort_keys=True)] for m in order])
    target=y.loc[tr,drug].to_numpy(dtype=float)
    prior=np.array([.5,.2,.1,.2])
    opt=minimize(lambda w:np.mean((target-Z@w)**2)/np.var(target)+.05*np.sum((w-prior)**2),prior,
                 method='SLSQP',bounds=[(0.,1.)]*4,constraints=[dict(type='eq',fun=lambda w:w.sum()-1)],
                 options=dict(ftol=1e-10,maxiter=500))
    assert opt.success
    choices['StackedBlend']=dict(models=order,weights=opt.x.tolist())
    choices['UniformBlend']=dict(models=order,weights=[.25]*4)
    choices['FS-Ridge']=dict(family='FS-Ridge',profile='pct3',alpha=1000.)
    dump(path/'locked_configs.json',choices);lock=digest(path/'locked_configs.json')
    pd.DataFrame(search).to_csv(path/'inner_search.csv',index=False)
    pd.DataFrame(Z,index=tr,columns=order).assign(y=target).to_csv(path/'inner_oof.csv',index_label='model_id')
    bank=Features(x,y[drug],c,tr)
    fits={m:Fitted(bank,choices[m]) for m in ['FS-Ridge',*order]}
    with open(path/'models.pkl','wb') as f:pickle.dump(fits,f,pickle.HIGHEST_PROTOCOL)
    assert digest(path/'locked_configs.json')==lock
    preds={m:model.predict(x.loc[te],c.loc[te]) for m,model in fits.items()}
    for m in ['StackedBlend','UniformBlend']:
        preds[m]=np.column_stack([preds[k] for k in order])@np.array(choices[m]['weights'])
    records=[];metrics=[]
    for method,pred in preds.items():
        assert np.isfinite(pred).all()
        metrics.append(dict(DRUG_ID=drug,Model=method,seed=-1,n=len(te),**score(y.loc[te,drug],pred)))
        records.append(pd.DataFrame(dict(DRUG_ID=drug,Model=method,seed=-1,model_id=te,y=y.loc[te,drug].to_numpy(),pred=pred)))
    pd.DataFrame(metrics).to_csv(path/'metrics.csv',index=False)
    pd.concat(records,ignore_index=True).to_csv(path/'predictions.csv',index=False)
    dump(path/'complete.json',dict(train_ids=tr.tolist(),heldout_ids=te.tolist(),locked_sha=lock,
         weights_sha=digest(path/'models.pkl'),seconds=time.perf_counter()-t))
    print(f'END {path.parent.name} {drug}: {time.perf_counter()-t:.1f}s',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--jobs',nargs='+',default=['all']);a=p.parse_args()
    started=time.perf_counter();x,y,c=load()
    dev,test=train_test_split(x.index,test_size=.2,random_state=42)
    splits=list(RepeatedKFold(n_splits=5,n_repeats=2,random_state=8027).split(dev))
    jobs=list(range(1,11))+['primary'] if a.jobs==['all'] else [int(j) if j!='primary' else j for j in a.jobs]
    for job in jobs:
        if job=='primary':train,held=dev,test;seed=12000;name='primary'
        else:
            tr,te=splits[job-1];train,held=dev[tr],dev[te];seed=12000+job;name=f'cv_{job:02d}'
            assert not set(train).union(held).intersection(test)
        dest=OUT/name;dest.mkdir(exist_ok=True)
        pd.concat([pd.DataFrame(dict(model_id=ids,role=role)) for role,ids in [('train',train),('heldout',held)]]).to_csv(dest/'split_ids.csv',index=False)
        for drug in DRUGS:run_drug(x,y,c,train,held,drug,dest/str(drug),seed)
        pd.concat([pd.read_csv(dest/str(d)/'metrics.csv') for d in DRUGS],ignore_index=True).to_csv(dest/'metrics.csv',index=False)
        pd.concat([pd.read_csv(dest/str(d)/'predictions.csv') for d in DRUGS],ignore_index=True).to_csv(dest/'predictions.csv',index=False)
    dump(OUT/('status_'+str(jobs[0])+'.json'),dict(status='completed',jobs=jobs,seconds=time.perf_counter()-started,finished_utc=datetime.now(timezone.utc).isoformat()))

if __name__=='__main__':main()
