# 基于高维基因表达数据的癌症药物敏感性预测

本实验使用 944 个细胞系的基因表达数据，预测六种药物的连续响应 `LN_IC50`。以 MK-1775（1179）为基准，比较单药预测、共享多个药物任务的预测，以及模型遇到未见癌种时的泛化表现。

[已运行的 Notebook](final.ipynb) · [实验报告 PDF](project/main.pdf) · [报告编译说明](project/README.md) · [完整仓库及 LaTeX 源码](https://github.com/JoshLLin/ML/tree/main/project)

## 小组成员

| 姓名 | 学号 | 分工 |
| --- | --- | --- |
| 林泽森 | 2413576 | 负责整体实验方案的设计与实施，完成数据预处理、AE-MLP 参考模型复现、特征筛选方法改进、网络结构优化及消融实验。负责多药物联合预测、跨癌种泛化与模型可解释性分析等高级实验的设计、代码实现和结果分析，完成第一至六章及第八章的撰写，并负责实验报告的整体统稿与排版。 |
| 宋坤远 | 2411241 | 负责模型稳定性与集成学习方向的两轮扩展实验。第一轮开展多随机种子训练、重复交叉验证及不同模型的稳定性分析，第二轮负责多视图特征构建、集成模型设计、权重优化及细胞系注释消融实验。完成两轮实验的代码实现、结果可视化与统计分析，并独立撰写第七章实验报告。 |
| 朱信博 | 2411339 | 参与实验前期的数据整理与探索性分析，协助统计各药物的有效样本数量、基因表达缺失情况及药物响应分布。参与不同模型预测结果的整理与对比分析，协助绘制训练损失曲线、预测散点图及模型性能对比图。查阅药物作用机制与潜在生物标志物相关文献，协助分析重要基因与药物敏感性之间的关联，并参与实验代码检查、复现流程整理及报告校对。 |

## 项目目录与代码说明

初级、中级和高级 A–C 在 [final.ipynb](final.ipynb) 中运行。高级 E 使用独立的 Python 脚本，见[运行步骤](#高级-e-独立运行)。

~~~text
├── final.ipynb            数据处理、模型训练、评价与可视化
├── data/                  五份课程数据（精简提交包需自行放入）
├── check_env.py           环境检查、依赖安装与 JupyterLab 启动
├── requirements.txt       主实验依赖及版本
├── results/               Notebook 运行后生成的指标、图表和权重
├── optimization_study/    高级 E
│   ├── study.py           第一轮多随机种子训练与交叉验证
│   ├── analyze.py         第一轮结果分析与制图
│   ├── predict.py         第一轮模型推理
│   └── round2/            第二轮集成学习、消融实验与结果核验
└── project/               报告 PDF 与图表生成脚本（完整仓库另含 LaTeX 源码）
~~~

## 实验环境配置与运行

克隆仓库或解压提交的 ZIP。建议使用 64 位 Python 3.12，也支持 3.11。以下命令均在 `final.ipynb` 所在目录执行，系统使用 `python3` 时按需替换 `python`。

**运行前准备数据：** 完整 GitHub 仓库已包含课程数据；按课程要求提交的压缩包没有附带数据文件。若 `data/` 为空或不存在，请先按[数据文件路径](#数据文件路径)放置五份课程数据，再执行环境检查及启动命令。

### 一键配置与启动

| 需求 | Windows 双击 | 命令行 |
| --- | --- | --- |
| 按需安装依赖并打开 Notebook（推荐） | [start.cmd](start.cmd) | `python check_env.py --start` |
| 仅检查环境和数据 | [check_env.cmd](check_env.cmd) | `python check_env.py` |
| 在 `.venv` 中安装依赖并复查 | — | `python check_env.py --setup` |


### 手动配置环境（Conda）

已有可用环境时，激活后运行 `python check_env.py`，再运行 `python -m jupyterlab final.ipynb`。新建 CUDA 11.8 环境可使用以下命令。

~~~powershell
conda create -n ml-final python=3.12.3 -y
conda activate ml-final
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name ml-final --display-name "Python (ml-final)"
python check_env.py
python -m jupyterlab final.ipynb
~~~

在 JupyterLab 中选择 **Python (ml-final)** 内核。Windows 或 Linux 仅使用 CPU 时，将 `/whl/cu118` 换成 `/whl/cpu`。其他平台见 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/#v251)。

### 高级 E 独立运行

高级E的两轮实验可分别运行，CPU 或 GPU 均可。详见[高级 E 实验说明](optimization_study/README.md)。

- **已有项目环境**时直接激活。使用 `.venv` 时，Windows PowerShell 执行 `.\.venv\Scripts\Activate.ps1`，macOS/Linux 执行 `source .venv/bin/activate`。
- **仅安装高级 E 依赖**时运行 `python -m pip install -r optimization_study/requirements.txt`。

**只核验第二轮结果可运行以下指令：**

~~~shell
python optimization_study/round2/export_results.py --verify --bootstrap
~~~

**重新训练与分析**会更新对应目录下的结果文件：

~~~shell
# 第一轮：多随机种子训练与稳定性分析
python optimization_study/study.py --stage all
python optimization_study/analyze.py

# 第二轮：集成学习、元数据消融与结果分析
python optimization_study/round2/round2.py --jobs all
python optimization_study/round2/ablate_metadata.py --jobs all
python optimization_study/round2/analyze_round2.py
~~~

查看[第一轮结果](optimization_study/RESULTS.md)和[第二轮结果](optimization_study/round2/RESULTS.md)。训练后的模型可分别用 [predict.py](optimization_study/predict.py) 和 [predict_round2.py](optimization_study/round2/predict_round2.py) 进行推理。

## 实际完成的实验层次及研究方向

完成初级全部任务、中级 a–d 四项改进实验，以及高级 a、b、c、e 四个研究方向。表中数字对应 [final.ipynb](final.ipynb) 的章节号。

| 实验层次 | 研究方向 | 实际完成的工作 | 对应位置 |
| --- | --- | --- | --- |
| 初级 | 单药回归与基准复现 | 对六种药物分别进行预处理、F 检验筛选、AE 预训练和 MLP 微调，与 FS-Ridge 比较 RMSE、MAE、R² | 1–3、10–11 |
| 中级 a | 特征筛选与降维 | 比较 F 检验与高方差基因筛选（HVG），考察输入基因数、PCA 主成分数和 AE 潜在维度的影响 | 4 |
| 中级 b | 自编码器结构与预训练 | 比较冻结编码器、分层微调、去噪预训练、联合重构和跳过预训练等策略 | 5 |
| 中级 c | 预测网络与超参数优化 | 在验证集上比较预测头结构、学习率、权重衰减、Dropout、噪声和重构权重 | 6 |
| 中级 d | 控制变量与改进分析 | 逐项替换模型组件，区分单项与组合效果，比较 16 套方案的误差、参数量和训练时间 | 7、10–11 |
| 高级 a | 多药物联合预测 | 用掩码损失处理缺失标签，比较独立网络、参数共享模型与多门控混合专家模型，分析辅助任务和逐药正负迁移 | 8、10、12 |
| 高级 b | 跨癌症类型泛化 | 按癌种分组做五折验证，在相同细胞系上比较随机划分与癌种留出结果，分析各组样本量与预测偏差 | 13–14 |
| 高级 c | 模型可解释性与潜在生物标志物 | 比较线性系数、输入梯度与重复置换结果，通过开发集五折重训检验基因排序稳定性，分析潜在维度与表达的关联 | 9、14 |
| 高级 e | 模型稳定性与集成学习 | 通过多随机种子训练和重复嵌套交叉验证评估模型稳定性，比较稀疏正则化与多视图集成方法，并开展元数据消融实验 | [代码](optimization_study/)、[独立运行](#高级-e-独立运行)、[报告第七章](project/main.pdf#page=21) |

## 数据文件路径

所有路径均相对于 `final.ipynb` 所在的项目根目录。原始数据来自课程提供的 Cell Model Passports RNA-Seq Summary 和 GDSC2 整理数据。完整 GitHub 仓库已包含五份数据；精简代码提交包按课程要求不重复提交原始数据集。助教若使用精简包，请将课程提供的原始文件放入项目根目录下的 `data/`（如不存在则新建），文件名及相对路径如下。

| 相对路径 | 内容 | 对齐字段 |
| --- | --- | --- |
| `data/expression_matrix.csv.gz` | 944 个细胞系、41,145 个基因的表达矩阵 | `model_id` |
| `data/drug_response.csv` | 944 个细胞系、295 种药物的响应矩阵 | `model_id` |
| `data/cell_metadata.csv` | 细胞系注释和癌种分组 | `model_id` |
| `data/gene_metadata.csv` | 基因编号与基因符号 | `gene_id` |
| `data/drug_metadata.csv` | 药物编号、名称、通路与响应列名 | `DRUG_ID` |

表达矩阵可直接读取 gzip 压缩文件。Notebook 支持 `expression_matrix.csv` 与 `expression_matrix.csv.gz`，两者同时存在时优先读取前者；高级 E 直接读取 `.csv.gz`。如果课程原件是 `expression_matrix.csv` 且 `data/expression_matrix.csv.gz` 尚不存在，可在项目根目录运行以下命令创建 gzip 文件（保留原始 CSV）：

~~~shell
python -c "import gzip, shutil; src=open('data/expression_matrix.csv','rb'); dst=gzip.open('data/expression_matrix.csv.gz','xb'); shutil.copyfileobj(src,dst); dst.close(); src.close()"
~~~

数据放置完成后，运行 `python check_env.py` 核对五份文件的内容摘要与依赖。检查通过后即可运行 `python check_env.py --start`，或手动启动 JupyterLab。若只查看 Notebook 已有输出或核验高级 E 第二轮已有结果，无需重新训练。

## 运行环境

| 项目 | Notebook 实验环境 |
| --- | --- |
| 系统与设备 | Windows，NVIDIA GeForce RTX 4060 Laptop GPU |
| Python 与深度学习 | Python 3.12.3，PyTorch 2.5.1（CUDA 11.8） |
| 数据处理与建模 | NumPy 1.26.4，pandas 2.2.2，SciPy 1.16.3，scikit-learn 1.5.1 |
| 绘图与交互 | Matplotlib 3.9.2，JupyterLab 4.5.9，IPython 8.27.0，ipykernel 6.31.0 |

高级 E 使用 macOS 和 CPU，详见[环境记录](optimization_study/results/environment.json)。硬件或库版本不同可能造成少量数值差异。

## Notebook 复现步骤

1. 按[实验环境配置与运行](#实验环境配置与运行)打开 `final.ipynb`，选择对应的 Python 内核。只核对已有输出时，直接查看即可。
2. 需要重新训练时，在 JupyterLab 的 **Kernel** 菜单选择 **Restart Kernel and Run All Cells**，按顺序运行全部单元。完整运行会更新 `results/` 下的同名文件，若需保留旧结果，请先备份。
3. 第 1–9 节完成数据划分、训练、验证、配置登记及解释分析。只做开发集实验时在第 9 节结束。第 10–12 节集中计算随机留出集指标并比较模型。第 13 节另做跨癌种五折评估，第 14 节汇总结果。
4. 运行结束后检查下表所列文件。初级、中级、多任务测试指标表分别应有 12、96、90 行数据。跨癌种折外预测表应有 5,457 行。高级权重清单记录各模型的权重路径、任务顺序、最佳轮次及 SHA-256。
5. 若需复现报告第六章的拟合集补充分析，先完整运行 Notebook，再进入 `project/`，依次执行 `python fit_interpretation.py`、`python prepare.py` 和 `python figures.py`。若需重新编译 PDF，请使用完整仓库中的 LaTeX 源码与图表素材，并按 [编译说明](project/README.md) 操作。精简提交包已附最终 PDF，无需重新编译。

## 结果文件

下表中的文件由 Notebook 在本地生成。

| 阶段 | 结果目录 | 主要文件 |
| --- | --- | --- |
| 初级 | `results/basic/` | `cell_splits.csv`、`test_metrics.csv`、`test_predictions.csv` |
| 中级 | `results/intermediate/` | `single_factor_validation.csv`、`locked_models.csv`、`final_test_metrics.csv`、`training_history.csv` |
| 高级 a | `results/advanced/` | `adv_checkpoint_manifest.csv`、`multitask_test_metrics.csv`、`multitask_paired_intervals.csv`、`transfer_vs_correlation.csv` |
| 高级 b | `results/advanced/` | `cross_cancer_split_ids.csv`、`cross_cancer_oof_predictions.csv`、`cross_cancer_metrics.csv`、`cross_cancer_by_lineage.csv` |
| 高级 c | `results/advanced/` | `stability_fold_features.csv`、`biomarker_stability.csv`、`gene_attributions_all.csv`、`latent_gene_links.csv` |

## 实验结果与分析

- **多药物联合预测**　在相同的输入特征和训练条件下，多任务模型与独立训练的单药模型在六种药物上的平均测试 RMSE 分别为 1.4022 和 1.4114。联合训练使三种药物的预测误差降低，另外三种升高，呈现出正迁移与负迁移并存的现象。
- **跨癌种泛化能力**　将测试样本所属的癌种从训练集中排除后，四种模型在同一批测试细胞系上的平均 RMSE 均高于随机划分时的水平。这说明随机划分可能高估模型对未见癌种的泛化能力。
- **模型可解释性**　在五折交叉验证中，按基因重要性选取每折排名前 30 的基因，比较不同折之间的重合程度。四种模型的平均 Jaccard 系数均低于 15%，表明基因重要性排序对训练样本的变化较为敏感。

## 实验局限

实验数据来源相对单一，尚未使用独立的外部数据集验证模型。模型识别出的重要基因反映了基因表达与药物敏感性之间的统计关联，其生物学意义仍需进一步验证。

**评价说明**　实验固定随机种子为 42，将 944 个细胞系划分为 604 个拟合样本、151 个验证样本和 189 个测试样本。早期版本已查看过测试结果，本次复核沿用原划分，在确定全部模型配置后统一评价。

**解释分析说明**　[Notebook](final.ipynb) 第 9.2、9.3 节使用验证集进行事后分析，[实验报告](project/main.pdf) 第六章使用拟合集重新计算。由于样本不同，两处的基因排名和相关系数可能有所差异。
