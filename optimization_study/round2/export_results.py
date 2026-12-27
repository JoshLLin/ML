"""Publish compact prediction evidence and independently verify reported metrics."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE/'results';PUB=HERE/'published';PUB.mkdir(exist_ok=True)

def export():
    sources={'nested':OUT/'nested/oof_predictions.csv','primary':OUT/'primary/predictions.csv'}
    files=[]
    for name,path in sources.items():
        frame=pd.read_csv(path)
        if 'repeat' not in frame:frame['repeat']=0
        wide=frame.pivot(index=['repeat','DRUG_ID','model_id','y'],columns='Model',values='pred').reset_index()
        target=PUB/f'{name}_predictions.csv.gz'
        wide.to_csv(target,index=False,compression={'method':'gzip','mtime':0})
        files.append(dict(path=target.name,rows=len(wide),sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    configs={};search=[];splits=[]
    jobs=[*sorted(OUT.glob('cv_??')),OUT/'primary'];assert len(jobs)==11
    for job in jobs:
        configs[job.name]={}
        role=pd.read_csv(job/'split_ids.csv');role['job']=job.name;splits.append(role)
        for drug in [1179,1054,1047,1003,1005,1060]:
            sub=job/str(drug)
            audit=json.loads((sub/'complete.json').read_text())
            compact={k:audit[k] for k in ['locked_sha','weights_sha','seconds']}
            for role in ['train_ids','heldout_ids']:
                compact[role+'_count']=len(audit[role])
                compact[role+'_sha256']=hashlib.sha256(json.dumps(audit[role]).encode()).hexdigest()
            configs[job.name][str(drug)]=dict(config=json.loads((sub/'locked_configs.json').read_text()),audit=compact)
            f=pd.read_csv(sub/'inner_search.csv');f['job']=job.name;f['DRUG_ID']=drug;search.append(f)
    (PUB/'locked_configs.json').write_text(json.dumps(configs,ensure_ascii=False,indent=2))
    pd.concat(search,ignore_index=True).to_csv(PUB/'inner_search.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.concat(splits,ignore_index=True).to_csv(PUB/'splits.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    for path in [PUB/'locked_configs.json',PUB/'inner_search.csv.gz',PUB/'splits.csv.gz']:
        files.append(dict(path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size))
    (PUB/'manifest.json').write_text(json.dumps(dict(files=files,notes='Actual out-of-fold and historical-test predictions; no weights required to check summary metrics.'),indent=2))

def verify():
    manifest=json.loads((PUB/'manifest.json').read_text())
    for entry in manifest['files']:
        assert hashlib.sha256((PUB/entry['path']).read_bytes()).hexdigest()==entry['sha256']
    checks=[]
    for phase in ['nested','primary']:
        wide=pd.read_csv(PUB/f'{phase}_predictions.csv.gz')
        methods=wide.columns.drop(['repeat','DRUG_ID','model_id','y'])
        rows=[]
        for (repeat,drug),f in wide.groupby(['repeat','DRUG_ID']):
            for method in methods:
                y=f.y.to_numpy();p=f[method].to_numpy();delta=y-p
                rows.append(dict(repeat=repeat,DRUG_ID=drug,Model=method,RMSE=np.sqrt(np.mean(delta**2)),
                                 MAE=np.mean(abs(delta)),R2=1-np.sum(delta**2)/np.sum((y-y.mean())**2)))
        computed=pd.DataFrame(rows).groupby('Model')[['RMSE','MAE','R2']].mean()
        expected=pd.read_csv(OUT/phase/'summary.csv',index_col='Model').loc[computed.index]
        error=float(abs(computed-expected[computed.columns]).to_numpy().max())
        checks.append(dict(phase=phase,rows=len(wide),max_error=error,passed=error<1e-8))
    assert all(c['passed'] for c in checks)
    (PUB/'verification.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks,indent=2))

def verify_bootstrap():
    import sys,tempfile
    sys.path.insert(0,str(HERE.parent))
    import analyze as paired
    checks=[]
    for phase in ['nested','primary']:
        wide=pd.read_csv(PUB/f'{phase}_predictions.csv.gz')
        long=wide.melt(id_vars=['repeat','DRUG_ID','model_id','y'],var_name='Model',value_name='pred')
        long['seed']=-1
        with tempfile.TemporaryDirectory() as temp:
            actual=paired.paired_intervals(long,Path(temp),repeat=phase=='nested')
        expected=pd.read_csv(OUT/phase/'paired_intervals.csv')
        merged=actual.merge(expected,on=['Model','reference'],suffixes=('_new','_saved'),validate='one_to_one')
        cols=['delta_RMSE','lower_95','upper_95','lower_adjusted','upper_adjusted']
        error=max(float(abs(merged[c+'_new']-merged[c+'_saved']).max()) for c in cols)
        checks.append(dict(phase=phase,bootstrap_max_error=error,passed=error<1e-8))
    assert all(c['passed'] for c in checks),checks
    (PUB/'bootstrap_verification.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--bootstrap',action='store_true');a=p.parse_args()
    if not a.verify:export()
    verify()
    if a.bootstrap:verify_bootstrap()
