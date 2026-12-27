# 基于高维基因表达数据的癌症药物敏感性预测

本实验使用 944 个细胞系的基因表达数据，预测六种药物的连续响应 `LN_IC50`。以 MK-1775（1179）为基准，比较单药预测、共享多个药物任务的预测，以及模型遇到未见癌种时的泛化表现。

[已运行的 Notebook](final.ipynb) · [实验报告 PDF](project/main.pdf) · [LaTeX 源码](project/main.tex) · [报告编译说明](project/README.md)

## 小组成员

| 姓名 | 学号 | 分工 |
| --- | --- | --- |
| 林泽森 | 2413576 | |
| 宋坤远 | 2411241 | |
| 朱信博 | 2411339 | |

## 部署与启动

克隆仓库，或在 GitHub 选择 **Code → Download ZIP** 并解压整个项目。五份数据已放在 [data/](data/) 中。以下命令都在 `final.ipynb` 所在目录执行。两种方式任选其一，启动后均不会自动训练。

### 快速部署

建议使用 **64 位 Python 3.12**，也支持 3.11。在 Windows 上，进入解压后的项目目录，双击 **[start.cmd](start.cmd)** 即可检查环境并打开实验。只想核对数据和依赖时，双击 **[check_env.cmd](check_env.cmd)**。

| 需求 | Windows 双击 | 命令行（Windows、macOS、Linux） |
| --- | --- | --- |
| 只检查环境和数据 | [check_env.cmd](check_env.cmd) | `python check_env.py` |
| 检查后打开 Notebook | [start.cmd](start.cmd) | `python check_env.py --start` |
| 仅准备独立环境并复查 | 使用右侧命令 | `python check_env.py --setup` |

如果系统使用 `python3` 命令，请把表中的 `python` 换成 `python3`。

- **只检查**会核对五份数据的 SHA-256，逐项检查依赖能否导入，并用少量合成数据测试统计函数、绘图和 PyTorch 矩阵运算。无需联网，不安装软件，不训练模型。退出码 0 表示通过，1 表示有错误。版本差异会单独提示。
- **启动**时优先使用项目的 `.venv/`，没有该目录时检查当前 Python。依赖不齐时，脚本会在 `.venv/` 中安装 [指定版本](requirements.txt) 并复查，首次安装需要联网。Windows 和 Linux 自动安装 CPU 版 PyTorch。已有可用 CUDA 环境时可直接用它启动。
- **检查通过**时终端显示“数据和基本运算检查通过”。若下载中断，恢复网络后重新运行 `python check_env.py --setup`，再启动。若数据校验失败，请对照下方文件名重新获取对应文件。

### 手动部署（Conda）

**已有可用环境**时，在 Anaconda Prompt 或已配置 Conda 的终端中运行 `conda activate 环境名`，将“环境名”换成实际名称。执行下面的检查命令，通过后启动 JupyterLab，打开 `final.ipynb` 并选择该环境的内核。

~~~shell
python check_env.py
jupyter lab
~~~

**从头复现原实验环境**时，在装有 Conda 和兼容 NVIDIA 驱动的 Windows 电脑上执行以下命令。这里使用原实验的 Python 3.12.3 和 CUDA 11.8 版 PyTorch，其余依赖版本见 [requirements.txt](requirements.txt)。

~~~powershell
conda create -n ml-final python=3.12.3 -y
conda activate ml-final
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name ml-final --display-name "Python (ml-final)"
python check_env.py
python -m jupyterlab final.ipynb
~~~

在 JupyterLab 中选择 **Python (ml-final)** 内核。以后只需在仓库根目录运行 `conda activate ml-final` 和 `python -m jupyterlab final.ipynb`。

没有 NVIDIA GPU 的 Windows 或 Linux 电脑可将上方安装 PyTorch 命令中的 `/whl/cu118` 换成 `/whl/cpu`。其他平台可参考 [PyTorch 2.5.1 安装说明](https://pytorch.org/get-started/previous-versions/#v251)。Notebook 自动检测 CUDA，没有可用 GPU 时使用 CPU，完整训练耗时会更长。

## 实际完成的实验层次及研究方向

完成初级全部任务、中级 a–d 四项改进实验，以及高级 a、b、c 三个研究方向。

| 实验层次 | 研究方向 | 实际完成的工作 | Notebook 章节 |
| --- | --- | --- | --- |
| 初级 | 单药回归与基准复现 | 对六种药物分别进行预处理、F 检验筛选、AE 预训练和 MLP 微调，与 FS-Ridge 比较 RMSE、MAE、R² | 1–3、10–11 |
| 中级 a | 特征筛选与降维 | 比较 F 检验与高方差基因筛选（HVG），考察输入基因数、PCA 主成分数和 AE 潜在维度的影响 | 4 |
| 中级 b | 自编码器结构与预训练 | 比较冻结编码器、分层微调、去噪预训练、联合重构和跳过预训练等策略 | 5 |
| 中级 c | 预测网络与超参数优化 | 在验证集上比较预测头结构、学习率、权重衰减、Dropout、噪声和重构权重 | 6 |
| 中级 d | 控制变量与改进分析 | 逐项替换模型组件，区分单项与组合效果，比较 16 套方案的误差、参数量和训练时间 | 7、10–11 |
| 高级 a | 多药物联合预测 | 用掩码损失处理缺失标签，比较独立网络、硬共享与多门控混合专家，分析辅助任务和逐药正负迁移 | 8、10、12 |
| 高级 b | 跨癌症类型泛化 | 按癌种分组做五折验证，在相同细胞系上比较随机划分与癌种留出结果，分析各组样本量与预测偏差 | 13–14 |
| 高级 c | 模型可解释性与潜在生物标志物 | 比较线性系数、输入梯度与重复置换结果，通过开发集五折重训检验基因排序稳定性，分析潜在维度与表达的关联 | 9、14 |

## 数据文件路径

所有路径均相对于 `final.ipynb` 所在的仓库根目录。原始数据来自课程提供的 Cell Model Passports RNA-Seq Summary 和 GDSC2 整理数据。五份文件已包含在 [data/](data/) 目录中。直接克隆仓库或下载仓库 ZIP 并解压即可，无需另行下载数据。

| 相对路径 | 内容 | 对齐字段 |
| --- | --- | --- |
| `data/expression_matrix.csv.gz` | 944 个细胞系、41,145 个基因的表达矩阵 | `model_id` |
| `data/drug_response.csv` | 944 个细胞系、295 种药物的响应矩阵 | `model_id` |
| `data/cell_metadata.csv` | 细胞系注释和癌种分组 | `model_id` |
| `data/gene_metadata.csv` | 基因编号与基因符号 | `gene_id` |
| `data/drug_metadata.csv` | 药物编号、名称、通路与响应列名 | `DRUG_ID` |

表达矩阵以 gzip 无损压缩。Notebook 和报告脚本直接读取压缩文件，无需安装 Git LFS 或手动解压矩阵。若同目录下已有 `expression_matrix.csv`，程序优先读取该文件。

## 运行环境

| 项目 | 本次实验环境 |
| --- | --- |
| 系统与设备 | Windows，NVIDIA GeForce RTX 4060 Laptop GPU |
| Python 与深度学习 | Python 3.12.3，PyTorch 2.5.1（CUDA 11.8） |
| 数据处理与建模 | NumPy 1.26.4，pandas 2.2.2，SciPy 1.16.3，scikit-learn 1.5.1 |
| 绘图与交互 | Matplotlib 3.9.2，JupyterLab 4.5.9，IPython 8.27.0，ipykernel 6.31.0 |

硬件或库版本不同可能造成少量数值差异。

## 复现实验步骤

1. 按[部署与启动](#部署与启动)中的任一方式打开 `final.ipynb`。快速部署时使用项目环境的 Python 内核，手动配置时选择对应的 Conda 内核。只核对已有输出时，直接查看即可。
2. 需要重新训练时，在 JupyterLab 的 **Kernel** 菜单选择 **Restart Kernel and Run All Cells**，按顺序运行全部单元。完整运行会更新 `results/` 下的同名文件，若需保留旧结果，请先备份。
3. 第 1–9 节完成数据划分、训练、验证、配置登记及解释分析。只做开发集实验时在第 9 节结束。第 10–12 节集中计算随机留出集指标并比较模型。第 13 节另做跨癌种五折评估，第 14 节汇总结果。
4. 运行结束后检查下表所列文件。初级、中级、多任务测试指标表分别应有 12、96、90 行数据。跨癌种折外预测表应有 5,457 行。高级权重清单记录各模型的权重路径、任务顺序、最佳轮次及 SHA-256。
5. 若需复现报告第六章的拟合集补充分析，先完整运行 Notebook，再进入 `project/`，依次执行 `python fit_interpretation.py`、`python prepare.py` 和 `python figures.py`。若只需编译 PDF，现有图表和表格已足够，可直接按 [编译说明](project/README.md) 操作。

## 结果文件

下表中的文件由 Notebook 在本地生成。

| 阶段 | 结果目录 | 主要文件 |
| --- | --- | --- |
| 初级 | `results/basic/` | `cell_splits.csv`、`test_metrics.csv`、`test_predictions.csv` |
| 中级 | `results/intermediate/` | `single_factor_validation.csv`、`locked_models.csv`、`final_test_metrics.csv`、`training_history.csv` |
| 高级 a | `results/advanced/` | `adv_checkpoint_manifest.csv`、`multitask_test_metrics.csv`、`multitask_paired_intervals.csv`、`transfer_vs_correlation.csv` |
| 高级 b | `results/advanced/` | `cross_cancer_split_ids.csv`、`cross_cancer_oof_predictions.csv`、`cross_cancer_metrics.csv`、`cross_cancer_by_lineage.csv` |
| 高级 c | `results/advanced/` | `stability_fold_features.csv`、`biomarker_stability.csv`、`gene_attributions_all.csv`、`latent_gene_links.csv` |

## 结果解读与局限

- 排序后的 944 个细胞系按种子 42 统一划为 604 个拟合、151 个验证和 189 个测试样本。单药模型逐药去掉缺失标签，多任务模型仅用有效标签计算损失。随机测试集共 1,093 条有效观测。早期版本已查看过这批测试结果，本次复核保留原划分，先锁定全部方案再集中评分。
- 六药硬共享与单药独立模型使用相同 MaxF 输入、表达样本和训练规则。六药平均测试 RMSE 分别为 1.4022 和 1.4114。差值为 −0.0092，按细胞系配对重采样的 95% 区间为 [−0.0493, 0.0316]。按点估计三种药误差下降，三种升高，整体收益仍不确定。逐药差值与区间（`results/advanced/transfer_vs_correlation.csv`）保留了未四舍五入的结果。
- 分组泛化另做五折评估。每折拟合、早停、留出三组的癌种互斥。比较随机划分时使用相同的测试细胞系。完整折外预测与 42 个癌种 × 6 种药物的明细另列，便于检查小样本和标签分布的影响。
- 稳定性分析只用 755 个开发样本，每折重新筛选 2,000 个基因，按基因 ID 比较四类模型的排序。重复置换在原验证集完成，每列打乱 20 次。均值与标准差描述置换影响，不能证明生物学因果关系。公开资料和推断边界见第 14.3 节。
- Notebook 第 9.2、9.3 节使用原验证集进行事后分析。报告第六章另用 604 个拟合样本复算归因与潜在维度，补充文件生成在 `project/supplement/`。两者使用的样本不同，排名和相关系数可能变化。
