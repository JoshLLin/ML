# 第二轮：稀疏模型、癌种协变量与多视图集成

查看 [RESULTS.md](RESULTS.md) 和 [PROTOCOL.md](PROTOCOL.md)。本轮保留第一轮不利结果，使用新的外层划分比较后续改进，不将这些结果称为独立外部验证。

## 方法

- FS-Ridge：前3% F检验基因，alpha1000，固定参照。
- ElasticNet：原12组合，在内层3折中选择；用全部外层训练样本重拟合。
- SparseENet：200/1000/3000基因，更广的L1/L2比例及正则强度路径。
- TissueENet：基因系数采用ElasticNet惩罚，癌种和测序来源系数采用岭惩罚；类别编码仅在拟合集建立。
- DualRidge：比较监督筛选、HVG和全基因表达视图，并调节癌种核；最终保存等价的原始空间系数以减少权重体积。
- UniformBlend：四个视图固定等权平均。
- StackedBlend：仅用内层折外预测学习非负、和为1的权重，并向预先固定的权重收缩。

所有算法都是确定性的。稳定性由5折×2次重复的外层划分检查，不把同一确定性模型重复运行当作初始化方差。外层评分不参与特征筛选、参数选择或集成权重拟合。

## 运行

依赖沿用上一级 `requirements.txt`，Python 3.12、CPU即可。本目录应位于原项目的 `optimization_study/round2/`，原项目根目录包含 `data/`。

```shell
python test_math.py
python round2.py --jobs all
python ablate_metadata.py --jobs all
python analyze_round2.py
python export_results.py
```

`--jobs all` 先执行10个外层划分，再用全部755个开发样本做原历史测试集复核。也可用 `--jobs 1 2 3` 等方式并行运行互不重叠的划分；`--jobs primary` 单独运行历史测试集复核。不要让两个进程同时写相同任务。每个进程限制为一个CPU计算线程，已完成且哈希匹配的任务可恢复。

## 结果与公平性

`results/cv_01` 至 `cv_10` 保存划分、内层搜索、选定参数、模型、预测；`results/nested` 保存完整外层OOF汇总与配对区间；`results/primary` 是755开发样本重拟合后的原测试集复核。全部方法的拟合样本数在同一次比较中一致。

旧实验只用604个拟合样本。与旧成绩比较时，必须同时说明训练数据增加和选参策略变化，不能把全部改善归因于算法。癌种/来源属于额外已有注释，含这些信息的模型与纯表达模型也应区分。固定参数的无元数据消融保存于各任务的 `ablation/`，不重新选择参数。

仓库版本只保留代码、报告、图表和关键结果。完整权重可运行上述命令重新生成；权重不需要加入Git。

`published/` 保留压缩的实际OOF/历史测试预测、划分和内层搜索记录，不需要模型权重即可独立核验统计结果：

```shell
python export_results.py --verify --bootstrap
```

## 推理

```shell
python predict_round2.py --job results/primary/1179 --expression ../../data/expression_matrix.csv.gz --metadata ../../data/cell_metadata.csv --method StackedBlend --output predictions.csv
```

输入按 `model_id` 对齐。未知癌种/来源由训练时的编码器处理，不能据此推断未见癌种具有相同泛化能力。
