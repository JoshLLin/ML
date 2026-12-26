# 癌症细胞系药物敏感性预测

打开 [final.ipynb](final.ipynb) 即可查看已运行的初级、中级和高级实验。[实验报告 PDF](project/main.pdf) 和 [报告源码](project/main.tex) 位于 `project/`。课程说明、原始数据、训练权重和本地生成的结果不随仓库上传。

## 结果入口

表中的文件路径相对于仓库根目录，完整执行 Notebook 后可在本地查看。

| 研究内容 | Notebook | 可直接核对的结果 |
| --- | --- | --- |
| 初级 AE-MLP 与 FS-Ridge | 第 1～3、10、11 节 | 统一划分（`results/basic/cell_splits.csv`） · 逐药指标（`results/basic/test_metrics.csv`） · 逐样本预测（`results/basic/test_predictions.csv`） |
| 中级特征、训练策略与超参数 | 第 4～7、10、11 节 | 单因素对照（`results/intermediate/single_factor_validation.csv`） · 锁定配置（`results/intermediate/locked_models.csv`） · 96 行指标（`results/intermediate/final_test_metrics.csv`） |
| 高级 a · 多任务与迁移 | 第 8、10、12 节 | 权重清单（`results/advanced/adv_checkpoint_manifest.csv`） · 训练曲线（`results/advanced/adv_training_curves.png`） · 逐样本预测（`results/advanced/multitask_test_predictions.csv`） · 90 行指标（`results/advanced/multitask_test_metrics.csv`） · 配对区间（`results/advanced/multitask_paired_intervals.csv`） |
| 高级 b · 跨癌种泛化 | 第 13、14 节 | 分折名单（`results/advanced/cross_cancer_split_ids.csv`） · 折外预测（`results/advanced/cross_cancer_oof_predictions.csv`） · 同细胞系比较（`results/advanced/cross_cancer_metrics.csv`） · 全部癌种明细（`results/advanced/cross_cancer_by_lineage.csv`） · 误差图（`results/advanced/adv_lineage_heatmap.png`） |
| 高级 c · 可解释性 | 第 9、14 节 | 折内筛选（`results/advanced/stability_fold_features.csv`） · 重要性稳定性（`results/advanced/biomarker_stability.csv`） · 重复置换（`results/advanced/gene_attributions_all.csv`） · 潜在表征（`results/advanced/latent_gene_links.csv`） |

## 怎样解读

- 排序后的 944 个细胞系按种子 42 统一划为 604 个拟合、151 个验证和 189 个测试样本。单药模型逐药去掉缺失标签，多任务模型仅用有效标签计算损失。随机测试集共 1,093 条有效观测。早期版本已查看过这批测试结果，本次复核保留原划分，先锁定全部方案再集中评分。
- 六药硬共享与单药独立模型使用相同 MaxF 输入、表达样本和训练规则。六药平均测试 RMSE 分别为 1.4022 和 1.4114。差值为 −0.0092，按细胞系配对重采样的 95% 区间为 [−0.0493, 0.0316]。按点估计三种药误差下降，三种升高，整体收益仍不确定。逐药差值与区间（`results/advanced/transfer_vs_correlation.csv`） 保留了未四舍五入的结果。
- 分组泛化另做五折评估。每折拟合、早停、留出三组的癌种互斥。比较随机划分时使用相同的测试细胞系。完整折外预测与 42 个癌种 × 6 种药物的明细另列，便于检查小样本和标签分布的影响。
- 稳定性分析只用 755 个开发样本，每折重新筛选 2,000 个基因，按基因 ID 比较四类模型的排序。重复置换在原验证集完成，每列打乱 20 次。均值与标准差描述置换影响，不能证明生物学因果关系。公开资料和推断边界见第 14.3 节。

## 复现

1. 在 `final.ipynb` 旁新建 `data/` 子目录，将课程提供的 `expression_matrix.csv`、`drug_response.csv`、`cell_metadata.csv`、`gene_metadata.csv`、`drug_metadata.csv` 直接放入 `data/`。生成的结果保存在同级的 `results/`。
2. 本次使用 Python 3.12.3、PyTorch 2.5.1、NumPy 1.26.4、pandas 2.2.2、SciPy 1.16.3、scikit-learn 1.5.1、Matplotlib 3.9.2、IPython 8.27.0 和 ipykernel 6.31.0。设备为 NVIDIA GeForce RTX 4060 Laptop GPU。
3. 从 `final.ipynb` 所在目录启动 Jupyter，重启内核并按顺序运行全部单元。第 10 节开始读取随机测试分区。仅需开发集分析时在第 9 节结束。完整运行会更新 `results/basic/`、`results/intermediate/` 和 `results/advanced/` 下的同名文件。
4. 高级权重清单给出每个网络的相对路径、任务顺序、特征表、标签均值与标准差、最佳轮次及 SHA-256。稳定性与跨癌种实验各自保留折分和特征表。不同硬件或软件版本可能导致小幅数值差异。
