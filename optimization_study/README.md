# 优化与多随机种子实验

本目录包含两轮扩展。第一轮缩小网络、残差学习与核方法未形成稳定优势；第二轮使用内层交叉验证、稀疏模型、多个表达视图和凸集成，在新的10个外层划分中取得一致改善。所有不利结果都保留。

- [第一轮完整报告](RESULTS.md)
- [第二轮完整报告](round2/RESULTS.md)
- [第二轮方法和运行说明](round2/README.md)
- [第一轮方案与限制](PROTOCOL.md)

## 运行

Python 3.12，CPU即可。在仓库根目录执行：

```shell
python -m pip install -r optimization_study/requirements.txt
python optimization_study/study.py --stage all
python optimization_study/analyze.py
python optimization_study/round2/round2.py --jobs all
python optimization_study/round2/ablate_metadata.py --jobs all
python optimization_study/round2/analyze_round2.py
```

默认从仓库根目录的data/读取课程数据。第一轮也可指定 `--data-root /path/to/ML`。原划分与先前结果核验表已附在reference/。第一轮最终训练和每个外层折都用相同10个种子，另用3个种子调参。第二轮是确定性稀疏/核模型，以新的5折×2次重复划分评价稳定性，不伪造初始化方差。

## 已提交的结果

包含报告、图表、指标摘要、种子明细、折间结果、选定配置与核验记录。第二轮published/还包含压缩的实际OOF/历史测试预测、全部内层搜索与划分，可直接核验：

```shell
cd optimization_study/round2
python export_results.py --verify --bootstrap
```

该核验不需要原始数据或模型权重。完整逐药原始CSV、训练曲线与权重由重跑生成，未全部放入Git；结果摘要中引用的哈希对应实际本地权重。恢复训练会识别缺失权重并重建。改变数据或参数时应另建结果目录，不能复用旧完成标记。

历史测试集已被前期实验查看，两轮均属于同一来源数据上的探索与复核。第二轮在同样本量对照下比较，不能将增加训练数据带来的收益冒充算法收益；独立外部数据和未见癌种仍需另行验证。

## 第一轮推理

```shell
python optimization_study/predict.py --job optimization_study/results/primary/1179 --expression data/expression_matrix.csv.gz --method SmallMLP --ensemble --output predictions.csv
```

先完成训练以生成权重。第二轮需要癌种/来源注释，其推理示例见对应README。
