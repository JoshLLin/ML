"""Remove metadata under frozen profiles/penalties and frozen stack weights."""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import round2 as r

HERE=Path(__file__).resolve().parent
class Reader(pickle.Unpickler):
    def find_class(self,module,name):
        if module=='__main__' and name=='Fitted':return r.Fitted
        return super().find_class(module,name)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--jobs',nargs='+',default=['all']);args=parser.parse_args()
    x,y,c=r.load()
    jobs=sorted(r.OUT.glob('cv_??'))+[r.OUT/'primary'] if args.jobs==['all'] else [r.OUT/('primary' if j=='primary' else f'cv_{int(j):02d}') for j in args.jobs]
    for job in jobs:
        if not (job/'metrics.csv').exists():continue
        all_metrics=[];all_pred=[]
        for drug in r.DRUGS:
            sub=job/str(drug);out=sub/'ablation';out.mkdir(exist_ok=True)
            if (out/'metrics.csv').exists():
                all_metrics.append(pd.read_csv(out/'metrics.csv'));all_pred.append(pd.read_csv(out/'predictions.csv'));continue
            original=json.loads((sub/'complete.json').read_text())
            cfg=json.loads((sub/'locked_configs.json').read_text())
            assert r.digest(sub/'locked_configs.json')==original['locked_sha']
            tr=pd.Index(original['train_ids']);te=pd.Index(original['heldout_ids'])
            bank=r.Features(x,y[drug],c,tr)
            tissue=dict(cfg['TissueENet']);tissue.pop('lam');tissue['family']='SparseENet'
            dual=dict(cfg['DualRidge']);dual['eta']=0.
            models=dict(TissueNoMeta=r.Fitted(bank,tissue),DualNoMeta=r.Fitted(bank,dual))
            weights=np.asarray(cfg['StackedBlend']['weights'])
            assert cfg['StackedBlend']['models']==['ElasticNet','SparseENet','TissueENet','DualRidge']
            r.dump(out/'config.json',dict(TissueNoMeta=tissue,DualNoMeta=dual,weights=weights.tolist(),parent_locked_sha=original['locked_sha']))
            with open(out/'models.pkl','wb') as f:pickle.dump(models,f,pickle.HIGHEST_PROTOCOL)
            frozen=r.digest(out/'config.json')
            predictions={m:model.predict(x.loc[te],c.loc[te]) for m,model in models.items()}
            old=pd.read_csv(sub/'predictions.csv').pivot(index='model_id',columns='Model',values='pred').loc[te]
            parts=np.column_stack([old.ElasticNet,old.SparseENet,predictions['TissueNoMeta'],predictions['DualNoMeta']])
            predictions['StackNoMeta']=parts@weights
            records=[];metrics=[]
            for m,p in predictions.items():
                records.append(pd.DataFrame(dict(DRUG_ID=drug,Model=m,seed=-1,model_id=te,y=y.loc[te,drug].to_numpy(),pred=p)))
                metrics.append(dict(DRUG_ID=drug,Model=m,seed=-1,n=len(te),**r.score(y.loc[te,drug],p)))
            m=pd.DataFrame(metrics);p=pd.concat(records,ignore_index=True)
            m.to_csv(out/'metrics.csv',index=False);p.to_csv(out/'predictions.csv',index=False)
            assert r.digest(out/'config.json')==frozen
            all_metrics.append(m);all_pred.append(p)
            print(f'ABLATION {job.name} {drug}',flush=True)
        pd.concat(all_metrics,ignore_index=True).to_csv(job/'ablation_metrics.csv',index=False)
        pd.concat(all_pred,ignore_index=True).to_csv(job/'ablation_predictions.csv',index=False)

if __name__=='__main__':main()
