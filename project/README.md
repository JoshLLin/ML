# 基于高维基因表达数据的癌症药物敏感性预测

打开 [main.pdf](main.pdf) 查看报告。正文在 [body.tex](body.tex)，第七章单独存放在 [extension.tex](extension.tex)，封面和排版在 [main.tex](main.tex)，参考资料在 [reference.bib](reference.bib)。

## 仅编辑并重新编译报告

在此目录打开 PowerShell，使用 TeX Live 2026 的 XeLaTeX、BibTeX 和 Windows 字体。所有图表、代码摘录和参考资料均已保存，无需运行训练或访问网络。

~~~powershell
latexmk -xelatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
~~~

也可以依次运行 `xelatex main.tex`、`bibtex main`、`xelatex main.tex`、`xelatex main.tex`。PDF 前三页依次为封面、摘要和目录，第一章从 PDF 第 4 页（页脚第 3 页）开始。目录按《综合实验.md》标出各章和小节对应的要求，标题和页码都可点击。工程使用 `photos/NKU.png` 和 14 幅结果图，16 份外部表格及 4 张正文内的表格。前六章的代码摘录来自 [原 Notebook](../final.ipynb)，第七章的摘录来自 [round2.py](../optimization_study/round2/round2.py)。行号在各段内重新开始。

## 用现有结果重建图表

脚本默认将本目录的父目录作为实验根目录。该目录包含 `final.ipynb` 和 [实验说明](../README.md)。仓库的 `data/` 已含五份输入，脚本可直接读取 `expression_matrix.csv.gz`，也兼容本地已有的 `expression_matrix.csv`。重建图表还需先用 Notebook 生成 `results/basic`、`results/intermediate`、`results/advanced`。本机 Python 为 `D:\Users\Lenovo\anaconda3\python.exe`。以下命令只更新本报告中的文件。若只要编译 PDF，可略过整段。

~~~powershell
$python = 'D:\Users\Lenovo\anaconda3\python.exe'
& $python -X utf8 fit_interpretation.py
& $python -X utf8 prepare.py
& $python -X utf8 figures.py
& $python -X utf8 extension.py
latexmk -xelatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
~~~

1. [fit_interpretation.py](fit_interpretation.py) 核对多任务模型权重文件与 MaxF 特征表的 SHA-256 校验值，按已保存划分只载入 604 个拟合细胞系的表达与标签。使用原网络推理，另拟合 Ridge 作为解释对照。不会更新原网络，也不会重新评价测试集。脚本生成的三个补充文件保存在 `supplement/`。若本地已有这些文件，可跳过第一条 Python 命令。
2. [prepare.py](prepare.py) 读取原实验及补充数据，在 `tables` 和 `snippets` 中生成表格和代码摘录。检查重复置换记录的均值与样本标准差。三个固定表格为 PCA 维度、搜索空间和分折样本数，直接排在正文内。
3. [figures.py](figures.py) 将训练曲线、逐药差值、分组偏差和归因画到 `photos`。曲线按原记录的模型标识、阶段及最佳轮次提取。图形依赖本机中文字体。
4. [extension.py](extension.py) 读取 [扩展实验](../optimization_study/README.md) 的汇总表、逐次训练记录和压缩预测，核验第二轮的样本划分、RMSE、MAE 和 R²，生成图 12–14、表 19–20 和集成代码摘录。表 18 直接写在第七章内。只重建第七章时，运行 `python -X utf8 extension.py` 后重新编译即可，无需训练或下载权重。

前三个 Python 文件均可追加一个实验根目录参数，例如 `python prepare.py D:\UniversityDocs\jun\ML\final`。脚本针对现有 102 个单元的版本。若增删 Notebook 单元或改用新实验结果，应同步核对摘录行号、手工表格、正文数字及结论。

## 正文与结果的对应关系

课程文件和本地生成的结果按相对路径列出。生成报告 PDF 所需的图表及代码摘录已随仓库保存。

| 内容 | 输入记录 |
|---|---|
| 第一、二章 | 各药样本数（`../results/basic/sample_counts.csv`）、各步特征数（`../results/basic/feature_counts.csv`）、测试预测（`../results/basic/test_predictions.csv`） 及训练记录 |
| 第三章 | 单因素控制（`../results/intermediate/single_factor_validation.csv`）、锁定方案（`../results/intermediate/locked_models.csv`）、损失记录（`../results/intermediate/training_history.csv`）、最终评价（`../results/intermediate/final_test_metrics.csv`） |
| 第四章 | 权重索引（`../results/advanced/adv_checkpoint_manifest.csv`）、重构权重搜索（`../results/advanced/multitask_lambda_val.csv`）、迁移差值（`../results/advanced/transfer_vs_correlation.csv`） |
| 第五章 | 分折名单（`../results/advanced/cross_cancer_split_ids.csv`）、折外预测（`../results/advanced/cross_cancer_oof_predictions.csv`）、分组明细（`../results/advanced/cross_cancer_by_lineage.csv`） |
| 第六章 | 五折稳定性（`../results/advanced/stability_fold_pairs.csv`）、拟合集归因（`supplement/fit_attribution.csv`）、潜在维度（`supplement/fit_latent.csv`）、逐次置换（`supplement/fit_permutation.npz`） |
| 第七章 | [第一轮训练种子和折外结果](../optimization_study/results/)、[第二轮的预测及配置](../optimization_study/round2/published/)、[模型对照、消融及配对区间](../optimization_study/round2/results/) |
| 第八章 | 课程说明（`../综合实验.md`）、[运行环境](../README.md)、[参考资料](reference.bib) |

## 复现范围

顺序执行原 Notebook 会重建原实验，包括第 9.2、9.3 节的验证集事后诊断，并更新原同名输出。需要重跑时宜在单独副本中按上级 README 的环境执行。第六章使用独立保存的拟合集补充结果，不能用原验证归因表替换。保留原测试划分是为了可比性。早期版本已查看过该批测试结果，本次复核没有为提高测试成绩更改方案或换种子。

