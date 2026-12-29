from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as tk
from matplotlib.lines import Line2D
import sys
base=Path(__file__).resolve().parent
W=base/'photos'
W.mkdir(exist_ok=True)
F=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else base.parent
DATA=F/'data'
B,I,A=[F/'results'/k for k in ('basic','intermediate','advanced')]
D=[1179,1054,1047,1003,1005,1060]
def rd(p):return pd.read_csv(p,encoding='utf-8-sig')
names=rd(DATA/'drug_metadata.csv').set_index('DRUG_ID').DRUG_NAME.to_dict()
navy='#263B53';teal='#087873';red='#BD5128';gray='#738599';purple='#664577';pale='#D5DFE5'
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':9.2,'axes.labelsize':9.4,'axes.titlesize':10.2,
'axes.titleweight':'bold','axes.titlepad':6,'axes.spines.top':False,'axes.spines.right':False,
'axes.spines.left':False,'axes.edgecolor':pale,'axes.titlecolor':navy,'axes.labelcolor':navy,
'axes.unicode_minus':False,'axes.axisbelow':True,'text.color':navy,'xtick.color':navy,'ytick.color':navy,
'xtick.major.size':2.5,'ytick.major.size':0,'xtick.labelsize':8.6,'ytick.labelsize':8.9,
'legend.frameon':False,'legend.fontsize':8.5,'lines.linewidth':1.65,'axes.grid':True,'axes.grid.axis':'y',
'grid.color':'#DDE4E9','grid.linewidth':.55,'figure.dpi':110,'savefig.dpi':310})
def save(f,n):
 f.savefig(W/(n+'.png'),bbox_inches='tight',pad_inches=.045,facecolor='white')
 plt.close(f)
Y=rd(DATA/'drug_response.csv')
f,ax=plt.subplots(figsize=(7.35,2.45),layout='constrained')
data=[Y[f'DRUG_{d}'].dropna() for d in D]
bp=ax.boxplot(data,vert=False,widths=.56,showfliers=True,patch_artist=True,medianprops={'color':'white','linewidth':1.7},
  whiskerprops={'color':gray},capprops={'color':gray},flierprops={'marker':'o','markersize':2.4,'markeredgewidth':.5,'markeredgecolor':gray,'markerfacecolor':'none'})
for p,k in zip(bp['boxes'],[teal,teal,purple,red,red,navy]):p.set(facecolor=k,edgecolor='none')
ax.set_yticks(range(1,7),[names[d] for d in D]);ax.invert_yaxis()
ax.grid(False);ax.grid(True,axis='x');ax.set_xlabel('药物响应  LN_IC50');ax.axvline(0,c=gray,lw=.85,ls='--')
save(f,'dist')
hist=rd(B/'training_history.csv')
f,axes=plt.subplots(2,3,figsize=(7.35,4.38),layout='constrained')
for i,(a,d) in enumerate(zip(axes.flat,D)):
 g=hist[(hist.DRUG_ID==d)&(hist.stage=='AE-MLP')]
 best=g.loc[g.val_mse.idxmin()]
 a.plot(g.epoch,g.fit_mse,c=teal,lw=1.5)
 a.plot(g.epoch,g.val_mse,c=red,lw=1.5)
 a.scatter(best.epoch,best.val_mse,s=29,c=red,edgecolor='white',lw=.75,zorder=4)
 a.set_title(f'{names[d]}    /    {int(best.epoch)}',loc='left',fontsize=9.1)
 a.set_ylim(bottom=0);a.xaxis.set_major_locator(tk.MaxNLocator(integer=True,nbins=4))
 if i%3==0:a.set_ylabel('预测 MSE')
 if i>=3:a.set_xlabel('微调轮次')
save(f,'predcurves')
f,axes=plt.subplots(1,2,figsize=(7.35,2.6),layout='constrained')
for j,(a,d) in enumerate(zip(axes,[1179,1005])):
 g=hist[(hist.DRUG_ID==d)&(hist.stage=='AE')]
 best=g.loc[g.val_mse.idxmin()]
 a.plot(g.epoch,g.fit_mse,c=teal,label='拟合集')
 a.plot(g.epoch,g.val_mse,c=red,label='验证集')
 a.scatter(best.epoch,best.val_mse,c=red,s=34,edgecolors='white',zorder=4)
 a.set_title(f'{names[d]}（第 {int(best.epoch)} 轮最优）',loc='left')
 a.set_xlabel('预训练轮次');a.set_ylabel('重构 MSE')
 a.legend(ncol=2,loc='upper right',handlelength=1.3)
save(f,'training')

t=rd(B/'test_predictions.csv')
f,axes=plt.subplots(2,3,figsize=(7.35,4.48),layout='constrained')
for ix,(d,a) in enumerate(zip(D,axes.flat)):
 g=t.loc[t.DRUG_ID==d]
 x,y=g['LN_IC50'],g['AE-MLP']
 mn,mx=min(x.min(),y.min())-.38,max(x.max(),y.max())+.38
 a.plot([mn,mx],[mn,mx],color=red,ls='--',lw=1.15,zorder=2)
 a.scatter(x,y,c=teal,s=9,alpha=.56,edgecolors='none')
 a.set(xlim=(mn,mx),ylim=(mn,mx));a.set_title(names[d],loc='left',fontsize=9.8)
 if ix%3==0:a.set_ylabel('预测值')
 if ix>=3:a.set_xlabel('实测值')
 a.xaxis.set_major_locator(tk.MaxNLocator(5));a.yaxis.set_major_locator(tk.MaxNLocator(4))
save(f,'scatter')
f,axes=plt.subplots(1,2,figsize=(7.35,2.56),layout='constrained')
for a,file,field,grp,cap,lab in zip(axes,['module_a_features','module_a_pca'],['k','latent_dim'],['Selector','Method'],['输入基因数量','表示维度'],[['F 检验','高方差'],['PCA-MLP','AE-MLP']]):
 g=rd(I/(file+'.csv')).groupby([grp,field],sort=False).val_rmse.mean().unstack(field)
 for i,(s,y) in enumerate(g.iterrows()):a.plot(range(len(y)),y.values,label=lab[i],color=[teal,red][i],marker=['o','s'][i],markersize=4.4)
 a.set_xticks(range(len(g.columns)),g.columns);a.set_xlabel(cap)
 a.set_ylim(bottom=g.min().min()-.019,top=g.max().max()+.049)
 a.legend(loc='upper center',ncol=2,handlelength=1.35)
axes[0].set_ylabel('六药平均验证 RMSE')
save(f,'dimension')
g=rd(I/'single_factor_summary.csv').iloc[:7].reset_index(drop=True)
f,a=plt.subplots(figsize=(7.35,2.65),layout='constrained')
s=['改用 F 检验','基因数减至 1,000','去掉去噪预训练中的噪声','去掉层归一化','将 GELU 换成 ReLU','去掉预训练权重衰减','去掉微调权重衰减']
order=np.argsort(g.delta_val.values)[::-1]
for i,k in enumerate(order):
 v=g.delta_val[k]
 a.barh(i,v,height=.52,color=teal if not i else navy)
 a.text(v+.0007,i,f'+{v:.4f}',va='center',fontsize=8.4)
a.set_yticks(range(7),[s[k] for k in order]);a.invert_yaxis();a.set_xlim(0,.056);a.grid(False);a.grid(True,axis='x')
a.set_xlabel('单项替换后相对完整 HVG 方案的验证 RMSE 变化')
save(f,'factors')
h=rd(A/'adv_training_history.csv')
f,axes=plt.subplots(1,2,figsize=(7.35,2.28),layout='constrained')
for a,key,title in zip(axes,['validation_reconstruction_mse','validation_rmse'],['验证集重构 MSE','六药平均验证 RMSE']):
 for i,(m,tag) in enumerate([('MT-Hard-6 (MaxF)','参数共享模型'),('MT-MMoE-6 (MaxF)','MMoE（6 种药物）'),('MT-MMoE-12 (MaxF)','MMoE（12 种药物）')]):
  g=h[(h.Model==m)&(h.metric==key)]
  co=[navy,red,teal][i]; a.plot(g.epoch,g.value,label=tag,c=co,lw=1.25)
  r=g.loc[g.value.idxmin()];a.scatter(r.epoch,r.value,s=23,color=co,zorder=4,edgecolors='white',linewidth=.45)
 a.set_title(title,loc='left');a.set_xlabel('训练轮次')
axes[0].legend(loc='upper right',handlelength=1)
save(f,'sharing')
g=rd(A/'transfer_vs_correlation.csv')
f,a=plt.subplots(figsize=(7.35,2.57),layout='constrained')
a.axvline(0,lw=.85,color=navy)
for i,r in g.iterrows():
 col=teal if r.delta_rmse<0 else red
 a.plot([r.lower_95,r.upper_95],[i,i],color=col,alpha=.8,lw=1.45)
 a.scatter(r.delta_rmse,i,color=col,s=31,zorder=5)
 a.text(.17,i,f'{r.delta_rmse:+.4f}',va='center',ha='left',color=col,fontsize=8.7)
a.set_yticks(range(6),g.Drug);a.invert_yaxis();a.grid(False);a.grid(True,axis='x')
a.set_xlim(-.18,.225);a.set_xticks(np.arange(-.15,.16,.05))
a.set_xlabel('测试 RMSE 差值（联合训练 − 独立训练）')
save(f,'transfer')
t=rd(A/'cross_cancer_pd0325901_lineages.csv').iloc[:8].copy()
f,a=plt.subplots(figsize=(7.35,3.05),layout='constrained')
cns=['非小细胞肺癌','小细胞肺癌','黑色素瘤','乳腺癌','结直肠癌','卵巢癌','B 细胞非霍奇金淋巴瘤','胶质母细胞瘤']
for i,r in t.iterrows():a.plot([r.q25,r.q75],[i,i],c=pale,lw=5,solid_capstyle='butt',label='实测四分位区间' if i==0 else None)
for key,lab,c,m,dy in [('obs_mean','实测均值',navy,'o',0),('FS-Ridge_pred_mean','岭回归',teal,'s',-.16),('MT-Hard-6 (MaxF)_pred_mean','多任务模型',red,'^',.16)]:
 a.scatter(t[key],np.arange(len(t))+dy,label=lab,c=c,marker=m,s=23,zorder=5)
a.set_ylim(7.6,-.63);a.set_yticks(range(8),[f'{ct}（{n}）' for ct,n in zip(cns,t.n)])
a.grid(False);a.grid(True,axis='x');a.set_xlabel('PD0325901  的  LN_IC50')
a.legend(ncol=4,loc='lower center',bbox_to_anchor=(.42,1.01),handlelength=1.2,columnspacing=1,fontsize=8.4)
save(f,'lineages')
g=rd(base/'supplement'/'fit_attribution.csv').query('Deep_Rank==1').set_index('DRUG_ID').loc[D]
f,a=plt.subplots(figsize=(7.35,2.56),layout='constrained')
a.axvline(0,color=navy,lw=1)
for i,(_,r) in enumerate(g.iterrows()):
 a.errorbar(r.Perm_mean,i,xerr=r.Perm_sd,fmt='o',markersize=5,color=teal if r.Perm_mean>0 else red,capsize=3)
a.set_yticks(range(6),[f'{r.Drug}   /   {r.gene_symbol}' for _,r in g.iterrows()],fontsize=8.6)
a.invert_yaxis();a.grid(False);a.grid(True,axis='x');a.set_xlabel('拟合集置换 RMSE 增量（均值与一个标准差）')
save(f,'perm')




log=rd(I/'training_history.csv')
meta=rd(I/'locked_models.csv')
f,axes=plt.subplots(1,2,figsize=(7.35,2.5),layout='constrained')
for j,(a,d) in enumerate(zip(axes,[1047,1005])):
 row=meta[(meta.Model=='Improved-HVG (Full)')&(meta.DRUG_ID==d)].iloc[0]
 g=log[(log.run_id==row.run_id)&(log.stage=='predict')].sort_values('epoch')
 best=g.loc[g.val_mse.idxmin()]
 assert best.epoch==row.best_epoch and np.isclose(np.sqrt(best.val_mse),row.val_rmse)
 a.plot(g.epoch,np.sqrt(g.fit_mse),c=teal,label='拟合集')
 a.plot(g.epoch,np.sqrt(g.val_mse),c=red,label='验证集')
 a.scatter(best.epoch,np.sqrt(best.val_mse),c=red,s=34,edgecolors='white',zorder=4)
 a.set_title(f'{names[d]}（第 {int(best.epoch)} 轮最优）',loc='left')
 a.set_xlabel('微调轮次')
 if j==0:a.set_ylabel('完整 HVG 方案的 RMSE')
 a.legend(ncol=2,loc='upper right',handlelength=1.4)
 a.set_ylim(top=a.get_ylim()[1]+.42)
save(f,'midtraining')
print('Charts',len(list(W.glob('*.png'))))

