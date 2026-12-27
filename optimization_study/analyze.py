"""Paired evaluation and visualizations for the preregistered optimization study."""
import os
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'
os.environ['MPLBACKEND']='Agg'
os.environ.setdefault('MPLCONFIGDIR',str(__import__('pathlib').Path(__file__).resolve().parent/'.mplconfig'))
from pathlib import Path
from datetime import datetime,timezone
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
FIG=HERE/'figures';FIG.mkdir(exist_ok=True)
DRUGS=[1179,1054,1047,1003,1005,1060]
REFS=['FS-Ridge','ElasticNet']
B=10000

def metric(y,p):
    diff=np.asarray(p)-np.asarray(y)
    return dict(RMSE=np.sqrt(np.mean(diff**2)),MAE=np.mean(abs(diff)),R2=1-np.sum(diff**2)/np.sum((y-np.mean(y))**2))

def summarize(metrics,folder):
    perseed=metrics.groupby(['Model','seed'],sort=False)[['RMSE','MAE','R2']].mean().reset_index()
    perseed.to_csv(folder/'per_seed_macro.csv',index=False)
    summary=perseed.groupby('Model',sort=False).agg(RMSE=('RMSE','mean'),RMSE_sd=('RMSE','std'),
          MAE=('MAE','mean'),R2=('R2','mean'),n_training_seeds=('seed','size'))
    for ref in REFS:
        reference=float(perseed[perseed.Model==ref].RMSE.iloc[0])
        summary['delta_vs_'+ref]=summary.RMSE-reference
        summary['wins_vs_'+ref]=perseed.assign(win=perseed.RMSE<reference).groupby('Model',sort=False).win.sum()
    threshold=min(float(perseed[perseed.Model==r].RMSE.iloc[0]) for r in REFS)
    summary['wins_vs_both']=perseed.assign(win=perseed.RMSE<threshold).groupby('Model',sort=False).win.sum()
    summary.to_csv(folder/'summary.csv')
    return perseed,summary

def make_cube(frame,cells,truth):
    seeds=sorted(frame.seed.unique())
    arrays=[]
    for seed in seeds:
        f=frame[frame.seed==seed]
        arrays.append(f.pivot(index='DRUG_ID',columns='model_id',values='pred').reindex(index=DRUGS,columns=cells).to_numpy())
    result=np.asarray(arrays)
    assert np.array_equal(np.isfinite(result),np.broadcast_to(np.isfinite(truth),result.shape))
    return result,seeds

def paired_intervals(predictions,folder,repeat=False):
    """Cluster bootstrap cells; additionally resample available initialization seeds.

    Repeats retain equal weight. These intervals condition on the fitted folds.
    """
    parts=sorted(predictions.repeat.unique()) if repeat else [0]
    if not repeat:predictions=predictions.assign(repeat=0)
    cells=sorted(predictions.model_id.unique())
    truth_frame=predictions[['DRUG_ID','model_id','y']].drop_duplicates()
    truth=truth_frame.pivot(index='DRUG_ID',columns='model_id',values='y').reindex(index=DRUGS,columns=cells).to_numpy()
    mask=np.isfinite(truth)
    rng=np.random.default_rng(20271227)
    cell_weights=rng.multinomial(len(cells),np.full(len(cells),1/len(cells)),size=B).astype(np.float64)
    counts=cell_weights@mask.T
    assert (counts>0).all()
    models=list(predictions.Model.unique())
    candidates=[m for m in models if m not in REFS]
    multiplicity=len(candidates)*len(REFS)
    seed_draws={}
    def weights_for(seeds):
        key=tuple(seeds)
        if key not in seed_draws:
            n=len(seeds)
            seed_draws[key]=rng.multinomial(n,np.full(n,1/n),size=B).astype(np.float64)/n
        return seed_draws[key]
    boot={};points={}
    for method in models:
        draws=[];point_parts=[]
        for repeat_id in parts:
            f=predictions[(predictions.Model==method)&(predictions.repeat==repeat_id)]
            cube,seeds=make_cube(f,cells,truth)
            errors=np.nan_to_num((cube-truth[None,:,:])**2)
            n=len(seeds)
            seed_weights=weights_for(seeds)
            if method.endswith(' ensemble'):
                parent=method[:-9]
                source=predictions[(predictions.Model==parent)&(predictions.repeat==repeat_id)]
                base,seed_ids=make_cube(source,cells,truth)
                sw=weights_for(seed_ids)
                sampled=np.einsum('bs,sdc->bdc',sw,np.nan_to_num(base),optimize=True)
                err=np.where(mask[None,:,:],(sampled-np.nan_to_num(truth)[None,:,:])**2,0.)
                loss=np.einsum('bc,bdc->bd',cell_weights,err,optimize=True)/counts
                draws.append(np.sqrt(loss).mean(1))
            else:
                loss=np.einsum('bc,sdc->bsd',cell_weights,errors,optimize=True)/counts[:,None,:]
                draws.append(np.sum(seed_weights*np.sqrt(loss).mean(2),axis=1))
            point_parts.append(float(np.sqrt(errors.sum(2)/mask.sum(1)[None,:]).mean()))
        boot[method]=np.mean(draws,axis=0)
        points[method]=np.mean(point_parts)
    rows=[]
    for candidate in candidates:
        for ref in REFS:
            delta=boot[candidate]-boot[ref]
            lo,hi=np.quantile(delta,[.025,.975])
            alo,ahi=np.quantile(delta,[.025/multiplicity,1-.025/multiplicity])
            rows.append(dict(Model=candidate,reference=ref,delta_RMSE=points[candidate]-points[ref],
                             lower_95=lo,upper_95=hi,lower_adjusted=alo,upper_adjusted=ahi,
                             comparisons=multiplicity,draws=B))
    table=pd.DataFrame(rows)
    table.to_csv(folder/'paired_intervals.csv',index=False)
    return table

def validate():
    checks=[]
    primary=OUT/'primary'
    for job in [primary,*sorted(OUT.glob('cv_??'))]:
        roles=pd.read_csv(job/'split_ids.csv')
        checks.append(dict(check=job.name+' split disjoint',passed=roles.model_id.is_unique))
        metrics=pd.read_csv(job/'metrics.csv');preds=pd.read_csv(job/'predictions.csv')
        max_error=0.
        for (drug,method,seed),f in preds.groupby(['DRUG_ID','Model','seed']):
            row=metrics[(metrics.DRUG_ID==drug)&(metrics.Model==method)&(metrics.seed==seed)].iloc[0]
            vals=metric(f.y.to_numpy(),f.pred.to_numpy())
            max_error=max(max_error,max(abs(row[k]-v) for k,v in vals.items()))
        checks.append(dict(check=job.name+' metrics independently recomputed',passed=max_error<1e-7,max_error=max_error))
        for drug in DRUGS:
            sub=job/str(drug)
            m=json.loads((sub/'complete.json').read_text())
            def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
            checks.append(dict(check=f'{job.name}/{drug} lock/weights',passed=
                digest(sub/'locked_configs.json')==m['lock_sha256'] and digest(sub/'fitted_models.pkl')==m['weights_sha256']))
    # Baseline parity is checked against the previous original-notebook run.
    previous=pd.read_csv(HERE/'reference/prior_final_test_metrics.csv')
    mappings={'FS-Ridge':'FS-Ridge (3%, α=1000)','ElasticNet':'FS-ElasticNet (val-tuned)',
              'AE-MLP':'Baseline AE-MLP','HVG-AE':'Improved-HVG (Full)'}
    current=pd.read_csv(primary/'metrics.csv')
    for name,original in mappings.items():
        seed=42 if name in ['AE-MLP','HVG-AE'] else -1
        now=current[(current.Model==name)&(current.seed==seed)].set_index('DRUG_ID').loc[DRUGS]
        old=previous[previous.Model==original].set_index('DRUG_ID').loc[DRUGS]
        error=float(abs(now.RMSE-old.RMSE).max())
        checks.append(dict(check=name+' prior seed42 parity',passed=error<1e-4,max_rmse_error=error))
    for job in sorted(OUT.glob('cv_??')):
        ids=set(pd.read_csv(job/'split_ids.csv').model_id)
        test=set(pd.read_csv(primary/'split_ids.csv').query("role=='heldout'").model_id)
        checks.append(dict(check=job.name+' excludes historical test',passed=not ids.intersection(test)))
    (OUT/'verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2,default=lambda v:v.item()))
    failures=[c for c in checks if not c['passed']]
    assert not failures,failures
    return checks

def figures(summary,perseed,ci,cv_summary,cv_ci):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    ordering=summary.sort_values('RMSE').index.tolist()
    fig,ax=plt.subplots(figsize=(10,6))
    values=summary.loc[ordering]
    colors=['#238a8d' if m in REFS else '#547aab' if not m.endswith('ensemble') else '#b7772b' for m in ordering]
    positions=np.arange(len(ordering))
    ax.errorbar(values.RMSE,positions,xerr=values.RMSE_sd.fillna(0),fmt='none',ecolor='#555',capsize=3)
    ax.scatter(values.RMSE,positions,c=colors,s=55,zorder=3)
    ax.set_yticks(positions,ordering)
    ax.invert_yaxis();ax.set_xlim(max(0,values.RMSE.min()-.1),values.RMSE.max()+.04)
    ax.set_xlabel('Six-drug mean test RMSE (error bars: training-seed SD)')
    ax.set_title('Historical holdout: all ten training seeds, no best-seed selection')
    fig.tight_layout();fig.savefig(FIG/'primary_comparison.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.7))
    methods=['AE-MLP','HVG-AE','SmallMLP','RidgeResidual']
    for position,method in enumerate(methods):
        rows=perseed[perseed.Model==method].sort_values('seed')
        jitter=np.linspace(-.14,.14,len(rows))
        ax.scatter(position+jitter,rows.RMSE,s=32,color='#547aab')
        old=rows.seed.to_numpy()==42
        ax.scatter(position+jitter[old],rows.loc[old,'RMSE'],s=70,facecolors='none',edgecolors='#b7772b',lw=1.8)
    ax.axhline(summary.loc['FS-Ridge','RMSE'],color='#238a8d',ls='--',label='FS-Ridge')
    ax.axhline(summary.loc['ElasticNet','RMSE'],color='#444',ls=':',label='ElasticNet')
    ax.set_xticks(range(len(methods)),methods)
    ax.set_ylabel('Six-drug mean test RMSE')
    ax.set_title('Ten fixed training seeds (gold outline: original seed 42)')
    ax.legend(frameon=False)
    fig.tight_layout();fig.savefig(FIG/'seed_variability.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
    for index,(ax,ref) in enumerate(zip(axes,REFS)):
        table=ci[ci.reference==ref].set_index('Model').reindex([m for m in ordering if m not in REFS])
        pos=np.arange(len(table));ax.axvline(0,color='#444',lw=1)
        ax.hlines(pos,table.lower_95,table.upper_95,color='#547aab',lw=2)
        ax.scatter(table.delta_RMSE,pos,color='#b7772b',s=22)
        ax.set_yticks(pos,table.index)
        if index==0:ax.invert_yaxis()
        ax.set_xlabel('Candidate minus '+ref+' RMSE')
        ax.set_title('Paired 95% interval vs '+ref)
    fig.tight_layout();fig.savefig(FIG/'paired_intervals.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    cv_values=cv_summary.sort_values('RMSE').RMSE
    ax.scatter(cv_values,np.arange(len(cv_values)),color='#238a8d',s=55)
    ax.set_yticks(np.arange(len(cv_values)),cv_values.index)
    ax.invert_yaxis();ax.set_xlabel('OOF RMSE: mean across two repeats and training seeds')
    ax.set_title('Development-only repeated nested validation (3 folds x 2 repeats)')
    fig.tight_layout();fig.savefig(FIG/'nested_validation.png',dpi=180);plt.close(fig)

def main():
    primary=OUT/'primary'
    metrics=pd.read_csv(primary/'metrics.csv');predictions=pd.read_csv(primary/'predictions.csv')
    perseed,summary=summarize(metrics,primary)
    ci=paired_intervals(predictions,primary)
    frames=[];fold_rows=[]
    for i,job in enumerate(sorted(OUT.glob('cv_??'))):
        frame=pd.read_csv(job/'predictions.csv')
        frame['repeat']=i//3+1;frame['fold']=i%3+1;frames.append(frame)
        m=pd.read_csv(job/'metrics.csv').groupby(['Model','seed'],sort=False)[['RMSE','MAE','R2']].mean().reset_index()
        m['repeat']=i//3+1;m['fold']=i%3+1
        fold_rows.append(m)
    assert len(frames)==6
    nested=OUT/'nested';nested.mkdir(exist_ok=True)
    oof=pd.concat(frames,ignore_index=True)
    oof.to_csv(nested/'oof_predictions.csv',index=False)
    fold=pd.concat(fold_rows,ignore_index=True)
    fold.to_csv(nested/'fold_metrics.csv',index=False)
    rows=[]
    for (repeat,method,seed,drug),f in oof.groupby(['repeat','Model','seed','DRUG_ID'],sort=False):
        rows.append(dict(repeat=repeat,Model=method,seed=seed,DRUG_ID=drug,**metric(f.y.to_numpy(),f.pred.to_numpy())))
    oof_metrics=pd.DataFrame(rows)
    oof_metrics.to_csv(nested/'oof_metrics.csv',index=False)
    repeat_macro=oof_metrics.groupby(['repeat','Model','seed'],sort=False)[['RMSE','MAE','R2']].mean().reset_index()
    repeat_macro.to_csv(nested/'repeat_seed_macro.csv',index=False)
    cv_summary=repeat_macro.groupby('Model',sort=False)[['RMSE','MAE','R2']].mean()
    fold_mean=fold.groupby(['repeat','fold','Model'],sort=False).RMSE.mean().unstack('Model')
    for ref in REFS:
        cv_summary['fold_wins_vs_'+ref]=fold_mean.lt(fold_mean[ref],axis=0).sum().reindex(cv_summary.index)
    cv_summary['fold_wins_vs_both']=fold_mean.lt(fold_mean[REFS].min(axis=1),axis=0).sum().reindex(cv_summary.index)
    cv_summary.to_csv(nested/'summary.csv')
    cv_ci=paired_intervals(oof,nested,repeat=True)
    checks=validate()
    figures(summary,perseed,ci,cv_summary,cv_ci)
    report(summary,ci,cv_summary,cv_ci,len(checks))
    print(summary.round(5).to_string())
    print('\nNESTED\n'+cv_summary.round(5).to_string())
    print(f'Verification: {len(checks)} checks passed')

def report(summary,ci,cv,cv_ci,n_checks):
    counts=dict(final_neural_fits=0,final_deterministic_fits=0,tuning_neural_fits=0,
                validation_evaluations=0,metric_rows=0,prediction_rows=0,
                residual_epoch_zero=0,residual_final_fits=0)
    for job in [OUT/'primary',*sorted(OUT.glob('cv_??'))]:
        for drug in DRUGS:
            train=pd.read_csv(job/str(drug)/'training_summary.csv')
            search=pd.read_csv(job/str(drug)/'validation_search.csv')
            counts['final_neural_fits']+=int((train.seed>=0).sum())
            counts['final_deterministic_fits']+=int((train.seed<0).sum())
            counts['tuning_neural_fits']+=int(search.seed.notna().sum())
            counts['validation_evaluations']+=len(search)
            counts['residual_epoch_zero']+=int(((train.Model=='RidgeResidual')&(train.best_epoch==0)).sum())
            counts['residual_final_fits']+=int((train.Model=='RidgeResidual').sum())
        counts['metric_rows']+=len(pd.read_csv(job/'metrics.csv'))
        counts['prediction_rows']+=len(pd.read_csv(job/'predictions.csv'))
    counts['all_neural_fits']=counts['final_neural_fits']+counts['tuning_neural_fits']
    (OUT/'training_counts.json').write_text(json.dumps(counts,indent=2))
    inference_path=OUT/'inference_verification.json'
    inference_count=sum(bool(r['passed']) for r in json.loads(inference_path.read_text())) if inference_path.exists() else 0
    def table(frame,cols):
        lines=['| 模型 | '+' | '.join(cols)+' |','|---|'+'---:|'*len(cols)]
        for name,row in frame.iterrows():
            lines.append('| '+name+' | '+' | '.join('—' if pd.isna(row[c]) else f'{row[c]:.4f}' for c in cols)+' |')
        return '\n'.join(lines)
    stable=[]
    for method in cv.index:
        if method in REFS:continue
        a=ci[ci.Model==method];b=cv_ci[cv_ci.Model==method]
        if len(a)!=2 or len(b)!=2:continue
        seed_ok=summary.loc[method,'n_training_seeds']==1 or summary.loc[method,'wins_vs_both']>=8
        passed=seed_ok and cv.loc[method,'fold_wins_vs_both']>=5 and (a.upper_adjusted<0).all() and (b.upper_adjusted<0).all()
        if passed:stable.append(method)
    elapsed=json.loads((OUT/'all_status.json').read_text())
    if (OUT/'seed_extension_status.json').exists():
        extension=json.loads((OUT/'seed_extension_status.json').read_text())
        if extension.get('base_finished_utc')==elapsed['finished_utc']:
            elapsed['elapsed_seconds']+=extension['elapsed_seconds']
    statement='满足本轮预设稳定判据的方案：'+', '.join(stable) if stable else '本轮没有方案同时满足预设的全部稳定超过判据。'
    text=f'''# 模型优化与多随机种子实验结果

{statement}

实验以六药等权平均 RMSE 为主指标。原604/151/189划分做10个训练种子；调参用另外3个种子，不挑最佳测试种子。另在原755个开发细胞内部做3折×2次重复嵌套评估，每折重新调参、预处理和训练两类新网络，最终也使用相同10个训练种子。原测试189个细胞完全不进入补充验证。

初次外层评价先用了3个最终训练种子；为保持集成成员数与原划分相同，固定所有配置后补齐至10个种子，没有再次调参或增加候选。初次3种子评价另存于 results/prior_3seed_evaluation。这是算力预算对齐的补充，不是新的独立数据验证。

## 主要发现

优化确实改善了旧AE方案，但没有形成对两种线性基准的稳定优势。混合核方法在原划分的RMSE为 {summary.loc['KernelBlend','RMSE']:.4f}，小型MLP集成为 {summary.loc['SmallMLP ensemble','RMSE']:.4f}，ElasticNet为 {summary.loc['ElasticNet','RMSE']:.4f}。混合核相对ElasticNet的配对95%区间仍跨零，校正多重比较后也没有稳定超过的证据。

更换划分后，重复嵌套验证的ElasticNet为 {cv.loc['ElasticNet','RMSE']:.4f}，混合核为 {cv.loc['KernelBlend','RMSE']:.4f}，小型MLP集成为 {cv.loc['SmallMLP ensemble','RMSE']:.4f}；后二者各有 {int(cv.loc['KernelBlend','fold_wins_vs_ElasticNet'])}/6、{int(cv.loc['SmallMLP ensemble','fold_wins_vs_ElasticNet'])}/6 个外层折胜过ElasticNet。原划分上的改善没有保留到重复划分中。

残差网络在原划分有 {int(summary.loc['RidgeResidual','wins_vs_both'])}/10 个种子同时胜过两个线性参照，均值 {summary.loc['RidgeResidual','RMSE']:.4f}、标准差 {summary.loc['RidgeResidual','RMSE_sd']:.4f}，相对ElasticNet的平均优势仅约 {summary.loc['ElasticNet','RMSE']-summary.loc['RidgeResidual','RMSE']:.4f}。旧HVG的10种子均值为 {summary.loc['HVG-AE','RMSE']:.4f}、标准差 {summary.loc['HVG-AE','RMSE_sd']:.4f}，原先seed42的1.3821明显偏向较有利的一次训练。单一种子不应代表稳定性能。

因此本轮继续以ElasticNet作为主要性能参照，保留混合核与小型网络集成作为探索结果；不依据原测试集上的排名继续修改配置后宣称独立确认。此次补充验证是随机细胞系划分，没有重新检验跨癌种迁移能力。

## 原划分：种子均值与集成分别报告

{table(summary.sort_values('RMSE'),['RMSE','RMSE_sd','MAE','R2'])}

SD只描述固定划分上的初始化/训练波动。线性和核模型是确定性的，未伪造10次训练。ensemble 是平均预测后重新计算指标，与10次RMSE的平均不同。历史测试集已被前期查看，这部分是探索性复核。

## 开发集内重复嵌套验证

{table(cv.sort_values('RMSE'),['RMSE','MAE','R2','fold_wins_vs_FS-Ridge','fold_wins_vs_ElasticNet','fold_wins_vs_both'])}

上表OOF指标先在每次重复中合并3个外层折，再逐药计算，最后平均重复与训练种子。外层训练只用内层拟合/验证挑选参数，外层评价值不反馈调参。六个折相互关联，不能当成六个独立样本做普通t检验。

两张结果表的评价样本和拟合样本规模不同，不能把原划分与开发集OOF的绝对数值差当作算法提升；应比较各表内部同一批样本上的模型差值。

## 稳定性与不确定性

判据预先写在 [PROTOCOL.md]({HERE/'PROTOCOL.md'})：随机网络至少8/10训练种子同时优于两种线性对照；补充验证至少5/6外层折分别优于两种对照；配对区间上限低于零。另对登记候选×两个参照进行Bonferroni校正，避免从多项比较中只选有利结果。集成单列评估。

固定划分的[配对区间]({primary_path('paired_intervals.csv')})、[种子结果]({primary_path('per_seed_macro.csv')})及嵌套验证的[配对区间]({OUT/'nested/paired_intervals.csv'})均已保存。按细胞系成组配对重采样，保留跨药物相关；随机网络还重采样现有训练种子。嵌套区间条件于本次拟合的折，不能覆盖新数据来源及完整重训练带来的全部不确定性。重复仅2次、最终初始化10次，校正后区间也受有限样本限制。

## 如何理解优化与消融

Ridge-tuned 相对课程固定Ridge衡量特征数与正则强度调参的收益。KernelBlend与Ridge-tuned是方案级比较，两者选中的特征数与正则化尺度可能不同，不能把全部差异单独归因于RBF非线性；后续需同输入的核消融。SmallMLP对比旧AE/HVG考察窄瓶颈、标签标准化和正则化的组合效果，不能把收益单独归因于某一个组件。RidgeResidual与同输入、同参数的Ridge-tuned比较，考察非线性残差的增量收益。残差网络包含第0轮线性模型，若最终停在0轮，表示该种子下没有验证收益，不能称为非线性贡献。

各药配置、验证搜索、最佳轮次、训练耗时和历史均存于 results/primary/药物ID，补充验证对应 results/cv_01 至 cv_06。原代码与报告保持原样，新增实验独立存放。总训练/搜索墙钟约 {elapsed['elapsed_seconds']/60:.2f} 分钟，分析与环境安装另计；设备为单线程CPU。

## 运行核验与图表

{n_checks}项检查通过，包括重新计算全部指标、划分互斥、配置与权重哈希、原线性与seed42网络对照一致、嵌套验证不含历史测试细胞。

本次另有{inference_count}项检查点重新加载推理核验，最大误差低于1e-7，见 results/inference_verification.json；固定与重复评价的重采样程序也通过相同预测/完美预测的已知结果检查。训练计数详见 results/training_counts.json：共{counts['all_neural_fits']}次神经网络拟合（含调参{counts['tuning_neural_fits']}次、最终{counts['final_neural_fits']}次），{counts['metric_rows']}行逐药指标、{counts['prediction_rows']}行预测记录。残差网络{counts['residual_final_fits']}次最终拟合中有{counts['residual_epoch_zero']}次保留第0轮线性解。

![原划分种子对比]({FIG/'primary_comparison.png'})

![逐种子波动]({FIG/'seed_variability.png'})

![配对区间]({FIG/'paired_intervals.png'})

![重复嵌套验证]({FIG/'nested_validation.png'})

本轮能检验同一来源细胞系上的重复训练与重复划分表现，不能保证在独立实验或未见癌种上同样超过线性模型。不得根据这次测试/外层结果继续修改方案后沿用同一结果宣称独立确认。
'''
    (HERE/'RESULTS.md').write_text(text,encoding='utf-8')
    (OUT/'conclusion.json').write_text(json.dumps(dict(stable_candidates=stable,checks_passed=n_checks,analysis_finished_utc=datetime.now(timezone.utc).isoformat()),indent=2))

def primary_path(name):return OUT/'primary'/name

if __name__=='__main__':main()
