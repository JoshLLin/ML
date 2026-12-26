"""报告的补充复核。仅用拟合行的表达与标签解释已锁定的网络，不更新权重。
在 project 运行 python fit_interpretation.py，或传入包含 data 和 results 的实验根目录。
输出与 Notebook 9.2、9.3 的验证集诊断分开保留。
"""
from pathlib import Path
import os, sys, hashlib, json
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

# 以下网络定义摘自 final.ipynb 第 42 单元。
class HardSharedAEMLP(nn.Module):
    def __init__(self, n_features, n_tasks, hidden_dim=256, latent_dim=64, head_dim=32,
                 dropout=0.2, with_decoder=True):
        super().__init__()
        self.with_decoder = with_decoder
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, latent_dim),
        )
        if with_decoder:
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, n_features),
            )
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, head_dim), nn.LayerNorm(head_dim),
                nn.GELU(), nn.Dropout(dropout), nn.Linear(head_dim, 1),
            ) for _ in range(n_tasks)
        ])

    def forward(self, x):
        z = self.encoder(x)
        yh = torch.cat([h(z) for h in self.heads], dim=1)
        xr = self.decoder(z) if self.with_decoder else None
        return yh, xr

out=Path(__file__).resolve().parent/'supplement'
out.mkdir(exist_ok=True)
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else out.parents[1]
data=root/'data'
a=root/'results'/'advanced'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,**kwargs):return pd.read_csv(p,encoding="utf-8-sig",**kwargs)
def restrict(file,ids,columns=None,dt=None):
    # 只扫描全表主键，按行号跳过验证和测试分区。
    path=data/file
    if file == 'expression_matrix.csv' and not path.is_file():
        path=data/'expression_matrix.csv.gz'
    keys=read(path,usecols=['model_id']).model_id
    assert keys.is_unique
    skip=(np.flatnonzero(~keys.isin(ids))+1).tolist()
    table=read(path,skiprows=skip,index_col='model_id',usecols=columns,dtype=dt)
    assert set(table.index)==set(ids)
    return table.loc[ids]
man=read(a/'adv_checkpoint_manifest.csv').set_index('Model').loc['MT-Hard-6 (MaxF)']
assert man.ndim==1 and man['run']=='shared'
weights=a/man.weights
params=a/(man.pool+'_features.csv')
assert sha(weights)==man.sha256 and sha(params)==man.features_sha256
sp=read(root/'results'/'basic'/'cell_splits.csv').set_index('model_id')
ids=sp.index[sp.split=='fit'].sort_values()
assert len(ids)==604 and sp.index.is_unique and len(sp)==944
tr=read(params,index_col='gene_id',float_precision='round_trip')
assert len(tr)==2000 and tr.index.is_unique
gmeta=read(data/'gene_metadata.csv',index_col='gene_id')
dmeta=read(data/'drug_metadata.csv',index_col='DRUG_ID')
drugs=json.loads(man.task_ids)
dcols=dmeta.loc[drugs,'LABEL_COLUMN'].tolist()
labels=restrict('drug_response.csv',ids,['model_id']+dcols)[dcols].to_numpy(dtype=np.float64)
x=restrict('expression_matrix.csv',ids,['model_id']+tr.index.tolist(),
           dict.fromkeys(tr.index,np.float32))[tr.index].to_numpy(dtype=np.float64)
x=np.where(np.isnan(x),tr['median'].to_numpy(dtype=np.float32),x)
x=((x-tr['mean'].to_numpy())/tr.scale.to_numpy()).astype(np.float32)
assert np.isfinite(x).all()
mu,sd=np.array(json.loads(man['mean'])),np.array(json.loads(man['std']))
np.testing.assert_allclose(np.nanmean(labels,axis=0),mu)
np.testing.assert_allclose(np.nanstd(labels,axis=0),sd)
device='cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32=False
net=HardSharedAEMLP(2000,len(drugs))
net.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
net.to(device).eval().requires_grad_(False)
X=torch.tensor(x,device=device)
print(device, X.shape, flush=True)
with torch.inference_mode():
    z=net.encoder(X).cpu().numpy().astype(float)
    base=net(X)[0].cpu().numpy()*sd+mu
    ref=np.sqrt(np.nanmean((base-labels)**2,axis=0))
    truth=torch.as_tensor(labels,device=device)
    keep=torch.isfinite(truth)
    mean_t,std_t=[torch.as_tensor(v,device=device) for v in (mu,sd)]
    # 全部 2000 列各置换 20 次。同一列同一次打乱在所有药之间共用，仅对有标签的行计分。
    rng=np.random.default_rng(943)
    delta=np.empty((20,x.shape[1],len(drugs)))
    n,k=x.shape
    for rep in range(20):
        for start in range(0,k,20):
            batch=min(k-start,20)
            tmp=X.expand(batch,-1,-1).clone()
            idx=torch.arange(batch,device=device)
            col=idx+start
            perm=torch.as_tensor(rng.random((batch,n)).argsort(axis=1),device=device)
            tmp[idx,:,col]=X[perm,col[:,None]]
            pred=net(tmp.flatten(0,1))[0].view(batch,n,-1).double()*std_t+mean_t
            err=torch.where(keep,(pred-truth).square(),0.)
            delta[rep,start:start+batch]=(err.sum(1)/keep.sum(0)).sqrt().cpu().numpy()-ref
        if rep%5==4: print('permutations',rep+1,flush=True)
assert np.isfinite(delta).all()
rank=lambda v:pd.Series(v).rank(ascending=False,method="first").to_numpy(dtype=int)
rows,latent=[],[]
for j,d in enumerate(drugs):
    obs=np.isfinite(labels[:,j])
    cur=X[obs].detach().requires_grad_(True)
    grad,=torch.autograd.grad(net(cur)[0][:,j].sum()*sd[j],cur)
    mag=(cur.detach()*grad).abs().mean(0).cpu().numpy()
    with threadpool_limits(limits=1):
        ridge=Ridge(alpha=1000).fit(x[obs],labels[obs,j])
    common=dict(DRUG_ID=d,Drug=dmeta.loc[d,'DRUG_NAME'],n=int(obs.sum()))
    rows.append(pd.DataFrame(dict(**common,gene_id=tr.index,gene_symbol=gmeta.loc[tr.index,'gene_symbol'].values,
        Deep_Rank=rank(mag),Ridge_Rank=rank(np.abs(ridge.coef_)),fit_RMSE=ref[j],
        Perm_mean=delta[:,:,j].mean(0),Perm_sd=delta[:,:,j].std(0,ddof=1),positive_rate=(delta[:,:,j]>0).mean(0))))
    c=np.corrcoef(z[obs].T,labels[obs,j])[:-1,-1]
    axis=int(np.nanargmax(np.abs(c)))
    v=z[obs,axis]-np.mean(z[obs,axis])
    xx=x[obs].astype(float)
    xx-=xx.mean(0)
    den=np.linalg.norm(xx,axis=0)*np.linalg.norm(v)
    r=np.divide(v@xx,den,out=np.zeros_like(den),where=den>0)
    gid=tr.index[np.argmax(np.abs(r))]
    latent.append(dict(**common,latent_dim=axis,response_r=c[axis],gene_id=gid,
          gene_symbol=gmeta.loc[gid,'gene_symbol'],expression_r=r[tr.index.get_loc(gid)]))
full=pd.concat(rows,ignore_index=True)
full.to_csv(out/'fit_attribution.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(latent).to_csv(out/'fit_latent.csv',index=False,encoding='utf-8-sig')
np.savez_compressed(out/'fit_permutation.npz',genes=np.asarray(tr.index,dtype=str),drugs=np.asarray(drugs),delta=delta)
print(full.loc[full.Deep_Rank==1,['Drug','n','gene_symbol','Ridge_Rank','Perm_mean','Perm_sd']].round(5).to_string(index=False))
print(pd.DataFrame(latent).round(4).to_string(index=False))

