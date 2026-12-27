"""Add the already registered seeds to frozen CV configurations; never retune."""
from pathlib import Path
from datetime import datetime,timezone
import json
import pickle
import shutil
import time
import numpy as np
import pandas as pd
import study
from predict import StudyUnpickler

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
started=time.perf_counter()
archive=OUT/'prior_3seed_evaluation'
archive.mkdir(exist_ok=True)
if not (archive/'nested').exists():
    shutil.copytree(OUT/'nested',archive/'nested')
for filename in ('design.json','all_status.json','conclusion.json','verification.json'):
    if not (archive/filename).exists():shutil.copy2(OUT/filename,archive/filename)
base_status=json.loads((OUT/'all_status.json').read_text())
x,y,metadata=study.load_data()
for job in sorted(OUT.glob('cv_??')):
    splits=pd.read_csv(job/'split_ids.csv')
    groups={r:pd.Index(f.model_id) for r,f in splits.groupby('role',sort=False)}
    full_metrics=[];full_predictions=[]
    for drug in study.DRUGS:
        sub=job/str(drug)
        completion=json.loads((sub/'complete.json').read_text())
        if completion['seeds']==study.TRAIN_SEEDS:
            full_metrics.append(pd.read_csv(sub/'metrics.csv'));full_predictions.append(pd.read_csv(sub/'predictions.csv'));continue
        assert study.sha(sub/'locked_configs.json')==completion['lock_sha256']
        assert study.sha(sub/'fitted_models.pkl')==completion['weights_sha256']
        backup=archive/job.name/str(drug);backup.mkdir(parents=True,exist_ok=True)
        for name in ('metrics.csv','predictions.csv','training_summary.csv','complete.json'):
            if not (backup/name).exists():shutil.copy2(sub/name,backup/name)
        bank=study.FeatureBank(x,y[drug],groups)
        cfg=json.loads((sub/'locked_configs.json').read_text())
        with open(sub/'fitted_models.pkl','rb') as f:models=StudyUnpickler(f).load()
        with open(sub/'preprocessing.pkl','rb') as f:old_params=pickle.load(f)
        for method in ['SmallMLP','RidgeResidual']:
            c=cfg[method];bank.get(c['selector'],c['k'])
            p=bank.parameters[c['selector'],c['k']];q=old_params[c['selector'],c['k']]
            assert p['genes']==q['genes']
            for name in ['median','mean','scale']:np.testing.assert_array_equal(p[name],q[name])
        metrics=pd.read_csv(sub/'metrics.csv');predictions=pd.read_csv(sub/'predictions.csv')
        metrics=metrics[~metrics.Model.str.endswith(' ensemble')]
        predictions=predictions[~predictions.Model.str.endswith(' ensemble')]
        training=pd.read_csv(sub/'training_summary.csv');history=pd.read_csv(sub/'history.csv')
        new_metrics=[];new_predictions=[];new_train=[];new_history=[]
        for method in ['SmallMLP','RidgeResidual']:
            c=cfg[method]
            for seed in study.TRAIN_SEEDS:
                if (method,seed) in models:continue
                model=study.NeuralFit(method,c,bank,seed,models['Ridge-tuned',-1] if method=='RidgeResidual' else None)
                models[method,seed]=model
                yp=model.predict(bank.heldout(c['selector'],c['k']));yt=bank.targets['heldout']
                new_metrics.append(dict(DRUG_ID=drug,Drug=metadata.loc[drug,'DRUG_NAME'],Model=method,seed=seed,n=len(yt),**study.score(yt,yp)))
                new_predictions.append(pd.DataFrame(dict(DRUG_ID=drug,model_id=bank.ids['heldout'],Model=method,seed=seed,y=yt,pred=yp)))
                new_train.append(dict(Model=method,seed=seed,time_s=model.seconds,val_rmse=model.val_rmse,best_epoch=model.best_epoch,params=model.params))
                new_history.extend(dict(Model=method,seed=seed,**row) for row in model.history)
        metrics=pd.concat([metrics,pd.DataFrame(new_metrics)],ignore_index=True)
        predictions=pd.concat([predictions,*new_predictions],ignore_index=True)
        ensemble_rows=[];ensemble_predictions=[]
        for method in ['SmallMLP','RidgeResidual']:
            f=predictions[predictions.Model==method]
            assert set(f.seed)==set(study.TRAIN_SEEDS)
            mean=f.groupby(['DRUG_ID','model_id'],sort=False).agg(y=('y','first'),pred=('pred','mean')).reset_index()
            mean['Model']=method+' ensemble';mean['seed']=-2
            ensemble_predictions.append(mean)
            ensemble_rows.append(dict(DRUG_ID=drug,Drug=metadata.loc[drug,'DRUG_NAME'],Model=method+' ensemble',seed=-2,n=len(mean),**study.score(mean.y,mean.pred)))
        metrics=pd.concat([metrics,pd.DataFrame(ensemble_rows)],ignore_index=True)
        predictions=pd.concat([predictions,*ensemble_predictions],ignore_index=True)
        metrics.to_csv(sub/'metrics.csv',index=False);predictions.to_csv(sub/'predictions.csv',index=False)
        pd.concat([training,pd.DataFrame(new_train)],ignore_index=True).to_csv(sub/'training_summary.csv',index=False)
        pd.concat([history,pd.DataFrame(new_history)],ignore_index=True).to_csv(sub/'history.csv',index=False)
        with open(sub/'fitted_models.pkl','wb') as f:pickle.dump(models,f,pickle.HIGHEST_PROTOCOL)
        assert study.sha(sub/'locked_configs.json')==completion['lock_sha256']
        completion.update(seeds=study.TRAIN_SEEDS,weights_sha256=study.sha(sub/'fitted_models.pkl'),seed_extension_only=True)
        study.dump(sub/'complete.json',completion)
        full_metrics.append(metrics);full_predictions.append(predictions)
        print(f'EXTENDED {job.name} {drug}',flush=True)
    pd.concat(full_metrics,ignore_index=True).to_csv(job/'metrics.csv',index=False)
    pd.concat(full_predictions,ignore_index=True).to_csv(job/'predictions.csv',index=False)
design=json.loads((OUT/'design.json').read_text())
design.update(initial_cv_seeds=[11,37,71],cv_seeds=study.TRAIN_SEEDS,extension='Frozen configurations; final training seeds aligned to primary ten seeds')
study.dump(OUT/'design.json',design)
study.dump(OUT/'seed_extension_status.json',dict(status='completed',base_finished_utc=base_status['finished_utc'],
           elapsed_seconds=time.perf_counter()-started,finished_utc=datetime.now(timezone.utc).isoformat()))
print(f'EXTENSION FINISHED {time.perf_counter()-started:.1f}s',flush=True)
