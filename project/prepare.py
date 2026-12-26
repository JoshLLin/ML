"""按已执行的 Notebook 和 CSV 导出表格、代码片段。"""
from pathlib import Path
import json,sys,textwrap
import pandas as pd,numpy as np
W=Path(__file__).resolve().parent
F=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else W.parent
DATA=F/'data'
B,I,A=[F/'results'/p for p in ('basic','intermediate','advanced')]
T=W/'tables';T.mkdir(exist_ok=True)
S=W/'snippets';S.mkdir(exist_ok=True)
nb=json.loads((F/'final.ipynb').read_text('utf8'))['cells']
assert len(nb)==102
for name,i,a,b in [('fit_only',10,2,9),('early_stop',14,24,30),('two_stages',16,9,16),('joint_step',22,153,157),('masked_mse',41,107,110),('group_split',88,28,32),('fold_fit',51,16,18)]:
    src=''.join(nb[i-1]['source']).splitlines()
    (S/(name+'.py')).write_text(textwrap.dedent('\n'.join(src[a-1:b]))+'\n',encoding='utf8')
def rd(p):return pd.read_csv(p,encoding='utf-8-sig')
def table(k,rows):
    txt=[' & '.join(map(str,r))+r' \\' for r in rows]
    (T/(k+'.tex')).write_text('\n'.join(txt)+'\n',encoding='utf8')
def f(x):return f'{x:.4f}'
def pm(x):return '$'+f'{x:+.4f}'+'$'
D=[1179,1054,1047,1003,1005,1060]
N=rd(DATA/'drug_metadata.csv').set_index('DRUG_ID').DRUG_NAME
Y=rd(DATA/'drug_response.csv').set_index('model_id')
sp=rd(B/'cell_splits.csv').set_index('model_id').split
rows=[]
for d in D:
    s=Y['DRUG_'+str(d)]
    rows.append([N[d],d,s.count(),s.isna().sum(),*s.groupby(sp).count().loc[['fit','validation','test']],f'{s.mean():.2f} $\\pm$ {s.std():.2f}'])
table('sample',rows)
table('early',[[N[int(x[0])],f'{int(x[1])}/{int(x[2])}',f(x[3]),f'{int(x[4])}/{int(x[5])}',f(x[6]),f(x[7])] for x in rd(B/'validation.csv').to_numpy()])
bs=rd(B/'test_metrics.csv')
rows=[]
for d in D+[None]:
    g=bs[bs.DRUG_ID==d] if d else bs
    v=g.groupby('Model')[['RMSE','MAE','R²']].mean().loc[['AE-MLP','FS-Ridge']].to_numpy().T.ravel()
    rows.append([N[d] if d else r'\rowcolor{emphrow}六药均值',*map(f,v)])
table('basic',rows)
s=rd(I/'module_b_strategies.csv').groupby('Strategy',sort=False)[['val_rmse','best_epoch','trainable_params','time_s']].mean()
tags=['预训练后端到端微调','跳过预训练','冻结编码器','预热后分层微调','去噪预训练','预训练后联合优化','从头联合优化','窄网络（64、16）','宽网络（256、64）','层归一化与 GELU']
table('strategy',[[tags[i],f(v.val_rmse),f'{v.best_epoch:.1f}',f'{v.trainable_params:,.0f}',f'{v.time_s:.2f}'] for i,(_,v) in enumerate(s.iterrows())])
mid=rd(I/'final_test_metrics.csv')
summ=mid.groupby('Model',sort=False)[['val_rmse','RMSE','MAE','R²','trainable_params','time_s']].mean()
tags=['基础 AE-MLP','F 检验 300 列','PCA 64 维','冻结编码器','分层微调','去噪预训练','从头联合训练','层归一化与 GELU','改进 F 检验方案',r'\rowcolor{emphrow}完整 HVG 方案','换为 1,000 列 F 检验','去掉噪声','去层归一化并换 ReLU','去两阶段权重衰减',r'\rowcolor{emphrow}FS-Ridge','FS-ElasticNet']
assert len(summ)==16 and summ.index[9]=='Improved-HVG (Full)'
table('all',[[tags[i],*map(f,v.iloc[:4]),f'{v.trainable_params:,.0f}',f'{v.time_s:.3f}'] for i,(_,v) in enumerate(summ.iterrows())])
h=rd(I/'training_history.csv')
b=bs[bs.Model=='AE-MLP'].set_index('DRUG_ID')
rows=[]
for d,v in mid[mid.Model=='Improved-HVG (Full)'].set_index('DRUG_ID').loc[D].iterrows():
    z=h[(h.run_id==v.run_id)&(h.stage=='predict')]
    assert np.isclose(z.val_mse.min()**.5,v.val_rmse)
    rows.append([N[d],f'{int(v.best_epoch)}/{len(z)}',f(v.fit_rmse),f(v.val_rmse),f(v.RMSE),pm(v.RMSE-b.loc[d,'RMSE'])])
table('hvg',rows)
lam=rd(A/'multitask_lambda_val.csv').pivot(index='Pool',columns='lambda_rec',values='mean_val_rmse')
table('lam',[[k[7:],*map(f,lam.loc[k])] for k in ['Shared-HVG','Shared-Hybrid','Shared-MaxF']])
mv=rd(A/'adv_locked_models.csv').set_index('Model')
mt=rd(A/'multitask_test_metrics.csv')
m=mt.pivot(index='DRUG_ID',columns='Model',values='RMSE')
rows=[]
for k,lab in zip(['ST-Hard','MT-Hard-6','ST-MMoE','MT-MMoE-6','MT-MMoE-12'],['独立编码器','硬共享六任务','独立专家网络','专家六任务','专家十二任务']):
    a=k+' (MaxF)';b=k+' (Hybrid)'
    rows.append([lab,f(mv.loc[a,'mean_val_rmse']),f(m[a].mean()),f(mv.loc[b,'mean_val_rmse']),f(m[b].mean()),f'{mv.loc[a,"params"]/1e6:.3f}',f'{mv.loc[a,"time_s"]:.2f}'])
table('mt',rows)
hard='MT-Hard-6 (MaxF)'
tm=mt[mt.Model==hard].set_index('DRUG_ID')
table('transfer',[[N[d],int(tm.loc[d,'n']),f(m.loc[d,'ST-Hard (MaxF)']),f(m.loc[d,hard]),f(tm.loc[d,'MAE']),f(tm.loc[d,'R²']),pm(m.loc[d,hard]-m.loc[d,'ST-Hard (MaxF)'])] for d in D])
oo=rd(A/'cross_cancer_metrics.csv')
ag=oo.groupby('Model',sort=False).mean(numeric_only=True)
table('group',[[l,f(g.Random_Test_RMSE),f(g.Unseen_SameTestIDs_RMSE),pm(g['ΔRMSE (SameIDs)']),f(g.Unseen_FullOOF_RMSE),f(g['Unseen_FullOOF_R²'])] for l,(_,g) in zip(['FS-Ridge','基础 AE-MLP','完整 HVG','六药硬共享'],ag.iterrows())])
z=oo.pivot(index='DRUG_ID',columns='Model',values='ΔRMSE (SameIDs)')
eta=rd(A/'cross_cancer_eta2.csv').set_index('DRUG_ID')
table('gaps',[[N[d],f'{eta.loc[d,"ANOVA_eta2 (%)"]:.1f}\\%',*[pm(z.loc[d,m]) for m in ag.index]] for d in D])
st=rd(A/'stability_fold_pairs.csv').groupby('Model').mean(numeric_only=True)
table('stability',[[l,t,f'{st.loc[k,"Top30_Jaccard (%)"]:.2f}\\%',f'{st.loc[k,"Spearman_rho"]:.3f}'] for k,l,t in [('Ridge','Ridge','系数绝对值'),('ElasticNet','ElasticNet','系数绝对值'),('ST-Hard','独立网络','输入乘梯度的绝对值均值'),('MT-Hard','硬共享网络','输入乘梯度的绝对值均值')]])
at=rd(W/'supplement/fit_attribution.csv')
lat=rd(W/'supplement/fit_latent.csv').set_index('DRUG_ID')
p=np.load(W/'supplement/fit_permutation.npz',allow_pickle=False)
o=rd(A/'stability_fold_importance.csv')
top=o[(o.Model=='MT-Hard')&(o['rank']<=30)]
rows=[]
for j,d in enumerate(D):
    tmp=at[at.DRUG_ID==d].set_index('gene_id').loc[p['genes']]
    np.testing.assert_allclose(p['delta'][:,:,j].mean(0),tmp.Perm_mean,atol=1e-12)
    np.testing.assert_allclose(p['delta'][:,:,j].std(0,ddof=1),tmp.Perm_sd,atol=1e-12)
    g=tmp[tmp.Deep_Rank==1].iloc[0]
    num=top[(top.DRUG_ID==d)&(top.gene_id==g.name)].fold.nunique()
    rows.append([N[d],g.gene_symbol,int(g.Ridge_Rank),f'{num}/5',f'{g.Perm_mean:.4f} $\\pm$ {g.Perm_sd:.4f}'])
table('genes',rows)
table('latent',[[N[d],int(g.n),int(g.latent_dim),f'{g.response_r:+.3f}',g.gene_symbol,f'{g.expression_r:+.3f}'] for d,g in lat.loc[D].iterrows()])
print(len(list(T.glob('*.tex'))),'tables')

