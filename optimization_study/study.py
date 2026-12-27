"""Controlled optimization, seed comparison, and nested repeated validation.

Run with the pinned Python environment. All selection uses fit/validation only.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ.setdefault('MPLBACKEND','Agg')
from pathlib import Path
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
import pickle
import platform
import random
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest,SelectPercentile,VarianceThreshold,f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge,ElasticNet
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from sklearn.model_selection import train_test_split,RepeatedKFold
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent if (HERE.parent/'data').is_dir() else HERE.parent/'latest_d3d7086'
OUT=HERE/'results'
OUT.mkdir(exist_ok=True)
DRUGS=[1179,1054,1047,1003,1005,1060]
TRAIN_SEEDS=[11,23,37,42,59,71,83,101,127,149]
TUNE_SEEDS=[3,7,19]
CV_SEEDS=TRAIN_SEEDS.copy()
EPOCHS=100
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

SMALL=[
 dict(selector='f_reg',k=500,hidden=64,latent=16,dropout=.3,wd=.01),
 dict(selector='f_reg',k=1000,hidden=64,latent=16,dropout=.3,wd=.03),
 dict(selector='hvg',k=2000,hidden=64,latent=16,dropout=.4,wd=.03),
 dict(selector='f_reg',k=1000,hidden=128,latent=16,dropout=.4,wd=.01),
]
RESIDUAL=[
 dict(hidden=32,latent=8,dropout=.5,wd=.1,bound=.25,noise=0.),
 dict(hidden=64,latent=16,dropout=.3,wd=.03,bound=.5,noise=0.),
 dict(hidden=64,latent=16,dropout=.5,wd=.1,bound=.5,noise=.1),
]

def dump(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=lambda v:v.item() if hasattr(v,'item') else str(v)))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)

def score(y,p):
    return dict(RMSE=float(np.sqrt(mean_squared_error(y,p))),MAE=float(mean_absolute_error(y,p)),R2=float(r2_score(y,p)))

def tensor(a):
    return torch.tensor(a,dtype=torch.float32)

def load_data():
    genes=pd.read_csv(SOURCE/'data/gene_metadata.csv').gene_id
    x=pd.read_csv(SOURCE/'data/expression_matrix.csv.gz',index_col='model_id',dtype=dict.fromkeys(genes,np.float32)).sort_index()
    y=pd.read_csv(SOURCE/'data/drug_response.csv',index_col='model_id',usecols=['model_id']+['DRUG_'+str(d) for d in DRUGS]).loc[x.index]
    y.columns=[int(c[5:]) for c in y.columns]
    metadata=pd.read_csv(SOURCE/'data/drug_metadata.csv').set_index('DRUG_ID')
    assert x.index.is_unique and x.index.equals(y.index)
    return x,y,metadata

class FeatureBank:
    def __init__(self,x,y,groups):
        self.x=x
        self.y=y
        self.groups=groups
        assert set(groups)=={'fit','validation','heldout'}
        assert len(set().union(*(set(g) for g in groups.values())))==sum(map(len,groups.values()))
        self.ids={r:y.loc[g].dropna().index for r,g in groups.items()}
        self.targets={r:y.loc[self.ids[r]].to_numpy(dtype=np.float64) for r in groups}
        xf=x.loc[self.ids['fit']]
        retained=xf.columns[xf.isna().mean()<=.2]
        imputer=SimpleImputer(strategy='median')
        filled=imputer.fit_transform(xf[retained])
        vt=VarianceThreshold(0)
        self.clean=vt.fit_transform(filled)
        self.genes=retained[vt.get_support()]
        self.medians=imputer.statistics_[vt.get_support()]
        self.f=f_regression(self.clean,self.targets['fit'])[0]
        self.var=self.clean.astype(np.float64).var(axis=0,ddof=1)
        self.cache={}
        self.parameters={}

    def get(self,selector,k):
        key=(selector,k)
        if key not in self.cache:
            if selector=='pct3':
                mask=SelectPercentile(f_regression,percentile=3).fit(self.clean,self.targets['fit']).get_support()
            elif selector=='f_reg':
                mask=SelectKBest(f_regression,k=min(k,self.clean.shape[1])).fit(self.clean,self.targets['fit']).get_support()
            elif selector=='hvg':
                order=np.argsort(self.var,kind='mergesort')[-min(k,len(self.var)):]
                mask=np.zeros(len(self.var),dtype=bool);mask[order]=True
            else:
                raise ValueError(selector)
            scaler=StandardScaler().fit(self.clean[:,mask])
            params=dict(genes=self.genes[mask].tolist(),median=self.medians[mask],mean=scaler.mean_,scale=scaler.scale_)
            self.parameters[key]=params
            values={}
            for role in ('fit','validation'):
                if role=='fit':
                    raw=self.clean[:,mask].astype(np.float64)
                else:
                    raw=self.x.loc[self.ids[role],params['genes']].to_numpy(dtype=np.float64)
                    raw=np.where(np.isnan(raw),params['median'],raw)
                values[role]=((raw-params['mean'])/params['scale']).astype(np.float32)
            self.cache[key]=values
        return self.cache[key]

    def heldout(self,selector,k):
        self.get(selector,k)
        params=self.parameters[selector,k]
        raw=self.x.loc[self.ids['heldout'],params['genes']].to_numpy(dtype=np.float64)
        raw=np.where(np.isnan(raw),params['median'],raw)
        out=((raw-params['mean'])/params['scale']).astype(np.float32)
        assert np.isfinite(out).all()
        return out

class AE(nn.Module):
    def __init__(self,n,improved=False):
        super().__init__()
        def block(a,b):
            return [nn.Linear(a,b),*([nn.LayerNorm(b)] if improved else []),nn.GELU() if improved else nn.ReLU(),nn.Dropout(.2)]
        self.encoder=nn.Sequential(*block(n,128),nn.Linear(128,32))
        self.decoder=nn.Sequential(*block(32,128),nn.Linear(128,n))
    def forward(self,x):
        return self.decoder(self.encoder(x))

def head(improved=False):
    return nn.Sequential(nn.Linear(32,32),*([nn.LayerNorm(32)] if improved else []),
                         nn.GELU() if improved else nn.ReLU(),nn.Dropout(.2),nn.Linear(32,1))

class SmallNet(nn.Module):
    def __init__(self,n,hidden,latent,dropout,bound=None):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(n,hidden),nn.LayerNorm(hidden),nn.GELU(),nn.Dropout(dropout),
                                   nn.Linear(hidden,latent),nn.GELU(),nn.Dropout(dropout))
        self.output=nn.Linear(latent,1)
        self.bound=bound
        if bound is not None:
            nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,x):
        z=self.output(self.encoder(x))
        return z if self.bound is None else self.bound*torch.tanh(z)

def train_stage(net,xf,yf,xv,yv,seed,wd=0.,noise=0.,patience=10,include_zero=False):
    xf,yf,xv,yv=map(tensor,(xf,yf,xv,yv))
    opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=wd)
    loader=DataLoader(TensorDataset(xf,yf),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
    ng=torch.Generator().manual_seed(seed+100)
    best,best_epoch=float('inf'),0
    history=[]
    if include_zero:
        net.eval()
        with torch.no_grad():best=float(nn.functional.mse_loss(net(xv),yv))
    best_weights=deepcopy(net.state_dict())
    for epoch in range(1,EPOCHS+1):
        net.train()
        for xb,yb in loader:
            if noise:
                xb_in=xb+noise*torch.randn(xb.shape,generator=ng)
            else:xb_in=xb
            opt.zero_grad(set_to_none=True)
            nn.functional.mse_loss(net(xb_in),yb).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            fit=float(nn.functional.mse_loss(net(xf),yf));val=float(nn.functional.mse_loss(net(xv),yv))
        assert np.isfinite([fit,val]).all()
        history.append(dict(epoch=epoch,fit_mse=fit,val_mse=val))
        if val<best:
            best,best_epoch,best_weights=val,epoch,deepcopy(net.state_dict())
        if epoch-best_epoch>=patience:break
    net.load_state_dict(best_weights);net.eval()
    return history,best_epoch

class NeuralFit:
    def __init__(self,kind,cfg,bank,seed,ridge=None):
        self.kind,self.cfg,self.seed=kind,cfg,seed
        self.selector=cfg.get('selector','f_reg')
        self.k=cfg.get('k',1000)
        self.ridge=ridge
        v=bank.get(self.selector,self.k)
        xf,xv=v['fit'],v['validation']
        yf,yv=bank.targets['fit'],bank.targets['validation']
        self.mean,self.std=0.,1.
        seed_all(seed)
        t=time.perf_counter()
        self.history=[]
        if kind in ('AE-MLP','HVG-AE'):
            improved=kind=='HVG-AE'
            ae=AE(xf.shape[1],improved)
            hist,_=train_stage(ae,xf,xf,xv,xv,seed,wd=1e-4 if improved else 0.,noise=.1 if improved else 0.)
            self.history.extend(dict(stage='pretrain',**r) for r in hist)
            hd=head(improved)
            self.net=nn.Sequential(deepcopy(ae.encoder),*list(hd.children()))
            hist,self.best_epoch=train_stage(self.net,xf,yf[:,None],xv,yv[:,None],seed,wd=1e-2 if improved else 0.)
        else:
            self.mean=float(yf.mean());self.std=float(yf.std())
            residual=kind=='RidgeResidual'
            self.net=SmallNet(xf.shape[1],cfg['hidden'],cfg['latent'],cfg['dropout'],cfg.get('bound'))
            if residual:
                assert ridge is not None
                tyf=(yf-ridge.predict(xf))/self.std
                tyv=(yv-ridge.predict(xv))/self.std
            else:
                tyf=(yf-self.mean)/self.std;tyv=(yv-self.mean)/self.std
            hist,self.best_epoch=train_stage(self.net,xf,tyf[:,None],xv,tyv[:,None],seed,wd=cfg['wd'],
                                              noise=cfg.get('noise',0.),patience=15,include_zero=residual)
        self.history.extend(dict(stage='predict',**r) for r in hist)
        self.seconds=time.perf_counter()-t
        self.params=sum(p.numel() for p in self.net.parameters())
        self.val_rmse=score(yv,self.predict(xv))['RMSE']

    def predict(self,x):
        with torch.inference_mode():p=self.net(tensor(x)).numpy().ravel().astype(np.float64)
        if self.kind=='RidgeResidual':return self.ridge.predict(x)+self.std*p
        return self.mean+self.std*p

class KernelFit:
    def __init__(self,xf,yf,cfg):
        self.x=xf.astype(np.float64)
        self.mean=float(yf.mean())
        self.cfg=cfg
        distance=cdist(self.x,self.x,'sqeuclidean')
        self.median=float(np.median(distance[np.triu_indices(len(xf),1)]))
        raw=self.kernel(self.x,distance)
        self.column_mean=raw.mean(axis=0);self.grand=float(raw.mean())
        centered=raw-self.column_mean[None,:]-raw.mean(axis=1)[:,None]+self.grand
        self.coef=np.linalg.solve(centered+cfg['alpha']*np.eye(len(xf)),yf-self.mean)
    def kernel(self,x,distance=None):
        if distance is None:distance=cdist(np.asarray(x,dtype=np.float64),self.x,'sqeuclidean')
        linear=np.asarray(x,dtype=np.float64)@self.x.T/self.x.shape[1]
        rbf=np.exp(-distance/(self.median*self.cfg['width']))
        return (1-self.cfg['mix'])*linear+self.cfg['mix']*rbf
    def predict(self,x):
        raw=self.kernel(x)
        centered=raw-self.column_mean[None,:]-raw.mean(axis=1)[:,None]+self.grand
        return self.mean+centered@self.coef

def tune_kernel(bank,search):
    cfg_base=dict(selector='f_reg',k=1000)
    v=bank.get('f_reg',1000)
    xf,xv=v['fit'].astype(np.float64),v['validation'].astype(np.float64)
    yf,yv=bank.targets['fit'],bank.targets['validation']
    dff=cdist(xf,xf,'sqeuclidean');dvf=cdist(xv,xf,'sqeuclidean')
    median=np.median(dff[np.triu_indices(len(xf),1)])
    lf=xf@xf.T/xf.shape[1];lv=xv@xf.T/xf.shape[1]
    best=(np.inf,None)
    for width in (.25,1.,4.):
        rf=np.exp(-dff/(median*width));rv=np.exp(-dvf/(median*width))
        for mix in (.25,.75,1.):
            kf=(1-mix)*lf+mix*rf;kv=(1-mix)*lv+mix*rv
            col=kf.mean(0);grand=kf.mean()
            kf=kf-col[None,:]-kf.mean(1)[:,None]+grand
            kv=kv-col[None,:]-kv.mean(1)[:,None]+grand
            vals,vecs=eigh(kf,check_finite=False)
            vals=np.maximum(vals,0)
            projection=vecs.T@(yf-yf.mean())
            for alpha in (.01,.1,1.,10.):
                pred=yf.mean()+kv@(vecs@(projection/(vals+alpha)))
                loss=score(yv,pred)['RMSE']
                cfg=dict(**cfg_base,width=width,mix=mix,alpha=alpha)
                search.append(dict(family='KernelBlend',config=json.dumps(cfg,sort_keys=True),val_rmse=loss))
                if loss<best[0]:best=(loss,cfg)
    return best[1]

def tune(bank,job):
    search=[];fixed={}
    v=bank.get('pct3',0)
    yf,yv=bank.targets['fit'],bank.targets['validation']
    fixed['FS-Ridge']=dict(selector='pct3',k=0,alpha=1000.)
    options=[]
    for alpha in (.1,.2,.5,1.):
        for ratio in (.1,.3,.5):
            cfg=dict(selector='pct3',k=0,alpha=alpha,l1_ratio=ratio)
            with warnings.catch_warnings(record=True) as records:
                warnings.simplefilter('always',ConvergenceWarning)
                m=ElasticNet(alpha=alpha,l1_ratio=ratio,max_iter=50000,tol=1e-3,random_state=42).fit(v['fit'],yf)
            converged=not any(issubclass(w.category,ConvergenceWarning) for w in records)
            loss=score(yv,m.predict(v['validation']))['RMSE']
            search.append(dict(family='ElasticNet',config=json.dumps(cfg,sort_keys=True),val_rmse=loss,converged=converged))
            if converged:options.append((loss,cfg))
    assert options
    fixed['ElasticNet']=min(options,key=lambda p:p[0])[1]
    options=[]
    for k in (300,1000,2000):
        v=bank.get('f_reg',k)
        for alpha in (100.,300.,1000.,3000.,10000.):
            cfg=dict(selector='f_reg',k=k,alpha=alpha)
            m=Ridge(alpha=alpha).fit(v['fit'],yf)
            loss=score(yv,m.predict(v['validation']))['RMSE']
            options.append((loss,cfg))
            search.append(dict(family='Ridge-tuned',config=json.dumps(cfg,sort_keys=True),val_rmse=loss))
    fixed['Ridge-tuned']=min(options,key=lambda p:p[0])[1]
    fixed['KernelBlend']=tune_kernel(bank,search)
    rcfg=fixed['Ridge-tuned']
    ridge=Ridge(alpha=rcfg['alpha']).fit(bank.get(rcfg['selector'],rcfg['k'])['fit'],yf)
    for kind,grid in [('SmallMLP',SMALL),('RidgeResidual',RESIDUAL)]:
        options=[]
        for index,base in enumerate(grid):
            cfg=dict(base)
            if kind=='RidgeResidual':cfg.update(selector=rcfg['selector'],k=rcfg['k'])
            losses=[]
            for seed in TUNE_SEEDS:
                fit=NeuralFit(kind,cfg,bank,seed,ridge if kind=='RidgeResidual' else None)
                losses.append(fit.val_rmse)
                search.append(dict(family=kind,candidate=index,seed=seed,config=json.dumps(cfg,sort_keys=True),
                                   val_rmse=fit.val_rmse,best_epoch=fit.best_epoch,time_s=fit.seconds))
            options.append((float(np.mean(losses)),cfg))
        fixed[kind]=min(options,key=lambda p:p[0])[1]
    pd.DataFrame(search).to_csv(job/'validation_search.csv',index=False)
    fixed['AE-MLP']=dict(selector='f_reg',k=1000)
    fixed['HVG-AE']=dict(selector='hvg',k=2000)
    dump(job/'locked_configs.json',fixed)
    return fixed

def evaluate_job(x,y,metadata,groups,job,seeds,reference=True):
    job.mkdir(parents=True,exist_ok=True)
    for role,ids in groups.items():
        assert len(set(ids))==len(ids)
    pd.concat([pd.DataFrame(dict(model_id=ids,role=role)) for role,ids in groups.items()]).to_csv(job/'split_ids.csv',index=False)
    all_metrics,all_predictions=[],[]
    for drug in DRUGS:
        sub=job/str(drug);sub.mkdir(exist_ok=True)
        required=('metrics.csv','predictions.csv','locked_configs.json','fitted_models.pkl','preprocessing.pkl',
                  'history.csv','training_summary.csv','validation_search.csv')
        if (sub/'complete.json').exists() and all((sub/name).is_file() for name in required) and json.loads((sub/'complete.json').read_text()).get('seeds')==list(seeds):
            print(f'RESUME {job.name} {drug}',flush=True)
            all_metrics.append(pd.read_csv(sub/'metrics.csv'));all_predictions.append(pd.read_csv(sub/'predictions.csv'))
            continue
        t=time.perf_counter()
        bank=FeatureBank(x,y[drug],groups)
        cfgs=tune(bank,sub)
        lock_hash=sha(sub/'locked_configs.json')
        fits={}
        histories=[];fitting=[]
        for method in ('FS-Ridge','ElasticNet','Ridge-tuned','KernelBlend'):
            cfg=cfgs[method];v=bank.get(cfg['selector'],cfg['k']);yf=bank.targets['fit']
            t_fit=time.perf_counter()
            if method=='KernelBlend':m=KernelFit(v['fit'],yf,cfg)
            elif method=='ElasticNet':m=ElasticNet(alpha=cfg['alpha'],l1_ratio=cfg['l1_ratio'],max_iter=50000,tol=1e-3,random_state=42).fit(v['fit'],yf)
            else:m=Ridge(alpha=cfg['alpha']).fit(v['fit'],yf)
            fits[method,-1]=m
            fitting.append(dict(Model=method,seed=-1,time_s=time.perf_counter()-t_fit,
                                val_rmse=score(bank.targets['validation'],m.predict(v['validation']))['RMSE']))
        methods=['SmallMLP','RidgeResidual']+(['AE-MLP','HVG-AE'] if reference else [])
        for method in methods:
            for seed in seeds:
                m=NeuralFit(method,cfgs[method],bank,seed,fits['Ridge-tuned',-1] if method=='RidgeResidual' else None)
                fits[method,seed]=m
                fitting.append(dict(Model=method,seed=seed,time_s=m.seconds,val_rmse=m.val_rmse,best_epoch=m.best_epoch,params=m.params))
                histories.extend(dict(Model=method,seed=seed,**r) for r in m.history)
        # Holdout transformation/scoring starts only after all configurations and weights are frozen.
        assert sha(sub/'locked_configs.json')==lock_hash
        with open(sub/'fitted_models.pkl','wb') as f:pickle.dump(fits,f,pickle.HIGHEST_PROTOCOL)
        with open(sub/'preprocessing.pkl','wb') as f:pickle.dump(bank.parameters,f,pickle.HIGHEST_PROTOCOL)
        model_hash=sha(sub/'fitted_models.pkl')
        records=[];metrics=[]
        for (method,seed),m in fits.items():
            cfg=cfgs[method]
            xt=bank.heldout(cfg['selector'],cfg['k'])
            yp=m.predict(xt)
            yt=bank.targets['heldout']
            assert yp.shape==yt.shape and np.isfinite(yp).all()
            metrics.append(dict(DRUG_ID=drug,Drug=metadata.loc[drug,'DRUG_NAME'],Model=method,seed=seed,n=len(yt),**score(yt,yp)))
            records.append(pd.DataFrame(dict(DRUG_ID=drug,model_id=bank.ids['heldout'],Model=method,seed=seed,y=yt,pred=yp)))
        predictions=pd.concat(records,ignore_index=True)
        for method in methods:
            frame=predictions[predictions.Model==method]
            mean=frame.groupby(['DRUG_ID','model_id'],sort=False).agg(y=('y','first'),pred=('pred','mean')).reset_index()
            mean['Model']=method+' ensemble';mean['seed']=-2
            records.append(mean)
            metrics.append(dict(DRUG_ID=drug,Drug=metadata.loc[drug,'DRUG_NAME'],Model=method+' ensemble',seed=-2,n=len(mean),**score(mean.y,mean.pred)))
        metrics=pd.DataFrame(metrics);predictions=pd.concat(records,ignore_index=True)
        metrics.to_csv(sub/'metrics.csv',index=False);predictions.to_csv(sub/'predictions.csv',index=False)
        pd.DataFrame(fitting).to_csv(sub/'training_summary.csv',index=False)
        pd.DataFrame(histories).to_csv(sub/'history.csv',index=False)
        dump(sub/'complete.json',dict(drug=drug,seeds=seeds,lock_sha256=lock_hash,weights_sha256=model_hash,
                                      fit_ids=bank.ids['fit'].tolist(),validation_ids=bank.ids['validation'].tolist(),
                                      holdout_ids=bank.ids['heldout'].tolist(),seconds=time.perf_counter()-t))
        all_metrics.append(metrics);all_predictions.append(predictions)
        print(f'END {job.name} {drug}: {time.perf_counter()-t:.1f}s, models {len(metrics)}',flush=True)
        print(metrics.groupby('Model',sort=False).RMSE.mean().round(4).to_string(),flush=True)
    pd.concat(all_metrics,ignore_index=True).to_csv(job/'metrics.csv',index=False)
    pd.concat(all_predictions,ignore_index=True).to_csv(job/'predictions.csv',index=False)

def main():
    global SOURCE
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['primary','cv','all'],default='all')
    parser.add_argument('--data-root',type=Path,help='Project directory containing data/ and final.ipynb')
    args=parser.parse_args()
    if args.data_root:SOURCE=args.data_root.resolve()
    started=time.perf_counter()
    environment=dict(python=sys.version,platform=platform.platform(),packages={p:importlib.metadata.version(p) for p in ['torch','numpy','pandas','scipy','scikit-learn']})
    dump(OUT/'environment.json',environment)
    dump(OUT/'design.json',dict(drugs=DRUGS,tuning_seeds=TUNE_SEEDS,training_seeds=TRAIN_SEEDS,cv_seeds=CV_SEEDS,
                              small_grid=SMALL,residual_grid=RESIDUAL,max_epochs=EPOCHS,source_notebook_sha256=sha(SOURCE/'final.ipynb')))
    x,y,metadata=load_data()
    dev,test=train_test_split(x.index,test_size=.2,random_state=42)
    fit,val=train_test_split(dev,test_size=.2,random_state=42)
    groups=dict(fit=fit,validation=val,heldout=test)
    assert (len(fit),len(val),len(test))==(604,151,189)
    old=pd.read_csv(HERE/'reference/cell_splits.csv').set_index('model_id').split
    assert set(old[old=='test'].index)==set(test)
    if args.stage in ('primary','all'):
        evaluate_job(x,y,metadata,groups,OUT/'primary',TRAIN_SEEDS,reference=True)
    if args.stage in ('cv','all'):
        rkf=RepeatedKFold(n_splits=3,n_repeats=2,random_state=2027)
        for index,(tr,te) in enumerate(rkf.split(dev)):
            inner_fit,inner_val=train_test_split(dev[tr],test_size=.2,random_state=3000+index)
            cv_groups=dict(fit=inner_fit,validation=inner_val,heldout=dev[te])
            assert not set().union(*(set(v) for v in cv_groups.values())).intersection(test)
            evaluate_job(x,y,metadata,cv_groups,OUT/f'cv_{index+1:02d}',CV_SEEDS,reference=False)
    dump(OUT/f'{args.stage}_status.json',dict(status='completed',elapsed_seconds=time.perf_counter()-started,
                                            finished_utc=datetime.now(timezone.utc).isoformat()))
    print(f'FINISHED {args.stage}: {time.perf_counter()-started:.1f}s',flush=True)

if __name__=='__main__':main()
