"""Aggregate the new outer splits, compare paired predictions, and report gains."""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import analyze as paired
OUT=HERE/'results'

def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p)
    return dict(RMSE=float(np.sqrt(np.mean((y-p)**2))),MAE=float(np.mean(abs(y-p))),R2=float(1-np.sum((y-p)**2)/np.sum((y-y.mean())**2)))

def validate(jobs):
    checks=[]
    for job in jobs:
        role=pd.read_csv(job/'split_ids.csv')
        checks.append(dict(check=job.name+' disjoint roles',passed=bool(role.model_id.is_unique)))
        m=pd.read_csv(job/'metrics.csv');p=pd.read_csv(job/'predictions.csv')
        maximum=0.
        for (drug,method),f in p.groupby(['DRUG_ID','Model']):
            row=m[(m.DRUG_ID==drug)&(m.Model==method)].iloc[0]
            v=metrics(f.y,f.pred)
            maximum=max(maximum,max(abs(row[k]-v[k]) for k in v))
        checks.append(dict(check=job.name+' metric recomputation',passed=maximum<1e-8,max_error=maximum))
        for drug in paired.DRUGS:
            sub=job/str(drug);r=json.loads((sub/'complete.json').read_text())
            h=lambda f:hashlib.sha256((sub/f).read_bytes()).hexdigest()
            checks.append(dict(check=f'{job.name}/{drug} locked files',passed=h('models.pkl')==r['weights_sha'] and h('locked_configs.json')==r['locked_sha']))
    assert all(q['passed'] for q in checks)
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2,default=lambda v:v.item()))
    return checks

def main():
    jobs=sorted(OUT.glob('cv_??'));assert len(jobs)==10
    frames=[];foldmetrics=[]
    original=pd.read_csv(HERE.parent/'reference/cell_splits.csv')
    historical=set(original.query("split=='test'").model_id)
    for index,job in enumerate(jobs):
        splits=pd.read_csv(job/'split_ids.csv')
        assert not set(splits.model_id).intersection(historical)
        p=pd.read_csv(job/'predictions.csv');p['repeat']=index//5+1;p['fold']=index%5+1;frames.append(p)
        m=pd.read_csv(job/'metrics.csv').groupby('Model')[['RMSE','MAE','R2']].mean().reset_index()
        m['repeat']=index//5+1;m['fold']=index%5+1;foldmetrics.append(m)
    pred=pd.concat(frames,ignore_index=True)
    assert not pred.duplicated(['repeat','Model','DRUG_ID','model_id']).any()
    dest=OUT/'nested';dest.mkdir(exist_ok=True)
    pred.to_csv(dest/'oof_predictions.csv',index=False)
    fold=pd.concat(foldmetrics,ignore_index=True);fold.to_csv(dest/'fold_metrics.csv',index=False)
    rows=[]
    for (repeat,method,drug),f in pred.groupby(['repeat','Model','DRUG_ID']):
        rows.append(dict(repeat=repeat,Model=method,DRUG_ID=drug,**metrics(f.y,f.pred)))
    frame=pd.DataFrame(rows);frame.to_csv(dest/'oof_metrics.csv',index=False)
    summary=frame.groupby('Model')[['RMSE','MAE','R2']].mean()
    f=fold.pivot(index=['repeat','fold'],columns='Model',values='RMSE')
    for ref in paired.REFS:summary['wins_vs_'+ref]=f.lt(f[ref],axis=0).sum().reindex(summary.index)
    summary['wins_vs_both']=f.lt(f[paired.REFS].min(axis=1),axis=0).sum().reindex(summary.index)
    summary.to_csv(dest/'summary.csv')
    ci=paired.paired_intervals(pred,dest,repeat=True)
    ablation_summary=None
    if all((job/'ablation_predictions.csv').exists() for job in jobs):
        ablations=[]
        for index,job in enumerate(jobs):
            a=pd.read_csv(job/'ablation_predictions.csv');a['repeat']=index//5+1;ablations.append(a)
        ap=pd.concat(ablations,ignore_index=True)
        original=pred[pred.Model.isin(['StackedBlend','TissueENet','DualRidge'])]
        ap=pd.concat([ap,original],ignore_index=True)
        ar=[]
        for (repeat,method,drug),f in ap.groupby(['repeat','Model','DRUG_ID']):
            ar.append(dict(repeat=repeat,Model=method,DRUG_ID=drug,**metrics(f.y,f.pred)))
        ablation_summary=pd.DataFrame(ar).groupby('Model')[['RMSE','MAE','R2']].mean()
        ablation_summary.to_csv(dest/'metadata_ablation_summary.csv')
    drug_summary=frame.groupby(['Model','DRUG_ID']).RMSE.mean().unstack('Model')
    drug_summary['Stack_minus_ElasticNet']=drug_summary.StackedBlend-drug_summary.ElasticNet
    drug_summary.to_csv(dest/'per_drug_summary.csv')
    primary=OUT/'primary'
    has_primary=(primary/'metrics.csv').exists()
    primary_summary=None;primary_ci=None
    if has_primary:
        primary_summary=pd.read_csv(primary/'metrics.csv').groupby('Model')[['RMSE','MAE','R2']].mean()
        primary_summary.to_csv(primary/'summary.csv')
        primary_ci=paired.paired_intervals(pd.read_csv(primary/'predictions.csv'),primary)
    checks=validate([*jobs,*([primary] if has_primary else [])])
    stable=[]
    for method in summary.index:
        if method in paired.REFS:continue
        interval=ci[ci.Model==method]
        if summary.loc[method,'wins_vs_both']>=8 and len(interval)==2 and (interval.upper_adjusted<0).all():stable.append(method)
    primary_confirmed=[]
    primary_note='原历史测试集复核尚未完成。'
    if primary_ci is not None:
        primary_confirmed=[m for m in stable if len(primary_ci[primary_ci.Model==m])==2 and (primary_ci[primary_ci.Model==m].upper_adjusted<0).all()]
        notes=[]
        for ref in paired.REFS:
            row=primary_ci[(primary_ci.Model=='StackedBlend')&(primary_ci.reference==ref)].iloc[0]
            verdict='区间低于零' if row.upper_adjusted<0 else '区间高于零' if row.lower_adjusted>0 else '区间跨零'
            notes.append(f"相对{ref}的校正区间为[{row.lower_adjusted:+.4f}, {row.upper_adjusted:+.4f}]，{verdict}")
        primary_note='；'.join(notes)+'。这些结果限于本次同来源的历史测试复核，不代表独立外部确认。'
    ablation_note='固定参数消融尚未齐全。'
    if ablation_summary is not None:
        delta=ablation_summary.loc['StackNoMeta','RMSE']-ablation_summary.loc['StackedBlend','RMSE']
        ablation_note=f"去掉元数据后，集成RMSE变化{delta:+.4f}。"
        if abs(delta)<.005:ablation_note+='本固定参数消融显示其直接变化较小，主要收益与表达视图及正则化预测的互补组合一致。'
        ablation_note+='元数据在子模型上的作用应分别分析，不能把全部改善归因于某一项输入。'
    conclusion=dict(development_stable_candidates=stable,primary_evaluated=has_primary,verification_checks=len(checks),
                    drugs_improved_vs_elasticnet=int((drug_summary.Stack_minus_ElasticNet<0).sum()),
                    primary_dual_adjusted_confirmed_candidates=primary_confirmed)
    (OUT/'conclusion.json').write_text(json.dumps(conclusion,indent=2))
    fig,ax=plt.subplots(figsize=(9,4.6))
    values=summary.RMSE.sort_values();ax.scatter(values,np.arange(len(values)),s=50,color='#238a8d')
    ax.set_yticks(np.arange(len(values)),values.index);ax.invert_yaxis()
    ax.set_xlabel('Six-drug mean OOF RMSE');ax.set_title('Round 2: 5-fold x 2 repeats, refit on full outer train')
    fig.tight_layout();fig.savefig(HERE/'round2_comparison.png',dpi=180);plt.close(fig)
    def table(s):
        if s is None:return '原测试集复核尚未执行。'
        text=['| 模型 | RMSE | MAE | R² |','|---|---:|---:|---:|']
        for method,row in s.sort_values('RMSE').iterrows():text.append(f'| {method} | {row.RMSE:.4f} | {row.MAE:.4f} | {row.R2:.4f} |')
        return '\n'.join(text)
    text=f'''# 第二轮优化结果

本轮重新设计特征与正则化方式，采用新的5折×2次重复外层评价。每折只在训练数据中做3折选择参数，并用该折全部训练数据重拟合；线性参照也使用相同训练样本。

## 开发集评价

{table(summary)}

按预先约定的至少8/10划分同时优于两种参照、且校正后配对区间上限小于0的开发集判据，满足的方案为：{', '.join(stable) if stable else '无'}。

StackedBlend相对ElasticNet的六药平均RMSE变化为 {summary.loc['StackedBlend','RMSE']-summary.loc['ElasticNet','RMSE']:+.4f}，相对降幅 {100*(1-summary.loc['StackedBlend','RMSE']/summary.loc['ElasticNet','RMSE']):.2f}%；相对Ridge降幅 {100*(1-summary.loc['StackedBlend','RMSE']/summary.loc['FS-Ridge','RMSE']):.2f}%。它在 {int(summary.loc['StackedBlend','wins_vs_both'])}/10 个划分同时胜过两种参照，按逐药OOF均值有 {int((drug_summary.Stack_minus_ElasticNet<0).sum())}/6 种药低于ElasticNet，逐药明细见 results/nested/per_drug_summary.csv。

该判据只说明本轮同来源数据内的表现，不代表独立外部确认。算法为确定性稀疏/核方法，10个划分不是10个初始化重复。重复折有关联，配对区间条件于本次拟合，不能覆盖全部训练数据变化。

## 原历史测试集复核（全部755开发样本重拟合）

{table(primary_summary)}

本表与旧604样本拟合的结果训练规模不同。当前表内部参照已匹配训练样本数；不能把更多训练数据的收益单独归因于模型结构。原测试集历史已被查看，仍属探索性复核。

{primary_note}

## 固定参数的元数据消融

{table(ablation_summary)}

NoMeta表示在相同特征/正则参数下去掉癌种与来源系数，并重新拟合基因系数；StackNoMeta保留原集成权重。该比较衡量固定配置下元数据贡献，不代表无元数据模型经过独立最优调参后的上限。

{ablation_note}

## 新方法与解释边界

SparseENet扩大特征数、正则强度与L1/L2比例搜索；TissueENet对基因做稀疏正则、对癌种及数据来源系数做岭惩罚；DualRidge比较全基因/HVG/监督筛选，并调节癌种核；UniformBlend固定等权组合四个视图；StackedBlend只在内层OOF拟合带收缩的非负凸权重。癌种与来源是额外已有注释，因此含元数据方案的收益同时包含输入信息变化，不能单独称为表达模型架构优势。

{len(checks)}项核验通过。完整划分、内层搜索、配置、预测与权重保存在 results/；配对区间见 results/nested/paired_intervals.csv。数学等价性检查见 math_checks.json。

![第二轮比较](round2_comparison.png)
'''
    (HERE/'RESULTS.md').write_text(text,encoding='utf-8')
    print(summary.round(5).to_string())
    if primary_summary is not None:print('\nPRIMARY\n'+primary_summary.round(5).to_string())
    print(json.dumps(conclusion))

if __name__=='__main__':main()
