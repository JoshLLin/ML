"""从两轮实验的已保存结果生成第七章图、表和代码摘录，无须载入模型或训练。"""
import ast
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "optimization_study"
FIRST = STUDY / "results"
SECOND = STUDY / "round2" / "results"
PUB = SECOND.parent / "published"
BASE = ["FS-Ridge", "ElasticNet"]
NETS = ["AE-MLP", "HVG-AE", "SmallMLP", "RidgeResidual"]
MODELS = BASE + ["SparseENet", "TissueENet", "DualRidge", "UniformBlend", "StackedBlend"]
LABELS = {"SmallMLP ensemble": "SmallMLP 集成", "RidgeResidual ensemble": "残差网络集成",
          "AE-MLP ensemble": "AE-MLP 集成", "HVG-AE ensemble": "HVG-AE 集成"}
INK, TEAL, RUST, MID, GRID = "#263B53", "#087873", "#BD5128", "#647B91", "#DCE5EB"
plt.rcParams.update({
    "font.family": "Microsoft YaHei", "font.size": 9.5, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": GRID, "axes.unicode_minus": False,
    "axes.spines.left": False, "axes.spines.right": False, "axes.spines.top": False,
    "axes.axisbelow": True, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.size": 2, "ytick.major.size": 0, "xtick.labelsize": 8.6,
    "ytick.labelsize": 9.3, "legend.frameon": False, "savefig.dpi": 320,
})


def save(fig, name):
    fig.savefig(HERE / "photos" / (name + ".png"), bbox_inches="tight", pad_inches=.04,
                facecolor="white")
    plt.close(fig)


def table(name, rows):
    tex = "\n".join(" & ".join(row) + r" \\" for row in rows) + "\n"
    (HERE / "tables" / (name + ".tex")).write_text(tex, encoding="utf-8")


def metrics(row):
    return [f"{row[c]:.4f}" for c in ["RMSE", "MAE", "R2"]]


def verify_second():
    """先分重复、分药计算指标，再等权汇总。保留同一细胞系不同药物的关联。"""
    splits = pd.read_csv(PUB / "splits.csv.gz")
    test = set(splits.query("job == 'primary' and role == 'heldout'").model_id)
    dev = set(splits.query("job == 'primary' and role == 'train'").model_id)
    assert len(test) == 189 and len(dev) == 755 and not (test & dev)
    for repeat in [1, 2]:
        seen = set()
        for k in range(1, 6):
            s = splits[splits.job == f"cv_{5*(repeat-1)+k:02}"]
            ids = set(s[s.role == "heldout"].model_id)
            assert s.model_id.is_unique and set(s.model_id) == dev and len(ids) == 151
            assert not (ids & seen)
            seen.update(ids)
        assert seen == dev
    for kind, expected in [("nested", 8728), ("primary", 1093)]:
        q = pd.read_csv(PUB / f"{kind}_predictions.csv.gz")
        assert len(q) == expected and not q.duplicated(["model_id", "repeat", "DRUG_ID"]).any()
        assert set(q.model_id) <= (dev if kind == "nested" else test)
        summary = pd.read_csv(SECOND / kind / "summary.csv", index_col="Model")
        scores = []
        for _, g in q.groupby(["repeat", "DRUG_ID"]):
            err = g[MODELS].sub(g.y, axis=0)
            scores.append(pd.DataFrame({"RMSE": np.sqrt((err**2).mean()), "MAE": err.abs().mean(),
                                        "R2": 1 - (err**2).sum() / ((g.y-g.y.mean())**2).sum()}))
        measured = pd.concat(scores).groupby(level=0).mean()
        np.testing.assert_allclose(measured, summary.loc[measured.index, measured.columns], atol=1e-9)
        print(kind, len(q), "predictions, three metrics verified")


def seed_results():
    single = pd.read_csv(FIRST / "primary/per_seed_macro.csv")
    summary = pd.read_csv(FIRST / "primary/summary.csv", index_col="Model")
    design = json.loads((FIRST / "design.json").read_text(encoding="utf-8"))
    order = BASE + ["Ridge-tuned", "KernelBlend"] + NETS + [m+" ensemble" for m in NETS]
    rows = []
    for m in order:
        row = summary.loc[m]
        name = LABELS.get(m, m)
        sd = f"{row.RMSE_sd:.4f}" if m in NETS else "—"
        rmse, mae, r2 = metrics(row)
        rows.append([name, rmse, sd, mae, r2])
    table("seed_results", rows)
    fig, ax = plt.subplots(figsize=(7.35, 2.76), layout="constrained")
    for i, m in enumerate(NETS):
        values = single[single.Model == m].set_index("seed").RMSE
        assert sorted(values.index) == design["training_seeds"]
        np.testing.assert_allclose([values.mean(), values.std()], summary.loc[m, ["RMSE", "RMSE_sd"]])
        # 同一列的近邻点分层排放，横坐标始终是原始 RMSE。
        ens = summary.loc[m + " ensemble", "RMSE"]
        piles = []
        offset = .36 if abs(values - ens).min() < .0019 else 0.
        for x in values.sort_values():
            for off in (0., -.18, .18, -.36, .36):
                if ((ens-x)/.0019)**2 + ((off-offset)/.215)**2 < 1:
                    continue
                if all(abs(v-x) > .00128 or h != off for v, h in piles):
                    piles.append((x, off))
                    break
        assert len(piles) == len(values)
        ax.plot([values.min(),values.max()], [i,i], color=GRID, lw=2, zorder=1)
        ax.scatter([p[0] for p in piles], [i+p[1] for p in piles],
                   s=25, color=TEAL, ec="white", lw=.55, zorder=3, label="单次训练" if not i else None)
        ax.scatter(ens, i+offset, marker="D", s=41, c=RUST, ec="white", lw=.65, zorder=4,
                   label="十次预测的等权集成" if not i else None)
    ax.axvline(summary.loc["ElasticNet","RMSE"], ls="--", color=INK, lw=1.1, label="ElasticNet")
    ax.set(yticks=np.arange(4), yticklabels=NETS, ylim=(3.59, -.50), xlim=(1.339, 1.442),
           xlabel="固定划分下六种药物的平均 RMSE")
    ax.grid(axis="x", color=GRID, lw=.6)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, fontsize=9.2)
    save(fig, "extension_seeds")


def outer_folds():
    data = pd.read_csv(FIRST / "nested/fold_metrics.csv")
    summary = pd.read_csv(FIRST / "nested/summary.csv", index_col="Model")
    folds = data.groupby(["repeat", "fold", "Model"]).RMSE.mean().unstack("Model")
    models = ["FS-Ridge","Ridge-tuned","KernelBlend","SmallMLP","SmallMLP ensemble",
              "RidgeResidual","RidgeResidual ensemble"]
    gap = folds[models].sub(folds.ElasticNet, axis=0).T
    np.testing.assert_array_equal((gap < 0).sum(axis=1), summary.loc[models, "fold_wins_vs_ElasticNet"])
    fig, ax = plt.subplots(figsize=(7.35, 2.67))
    ax.set(xlim=(-.6, 7.35), ylim=(6.55, -1.45))
    ax.axis("off")
    for i, m in enumerate(models):
        ax.text(-.68, i, LABELS.get(m, m), ha="right", va="center", fontsize=9.1)
        for j, value in enumerate(gap.loc[m]):
            rgb = np.array(to_rgb(TEAL if value < 0 else RUST))
            face = 1 - (1-rgb)*(.09 + .39*min(abs(value)/.055, 1))
            x = j + .16*(j>=3)
            ax.add_patch(plt.Rectangle((x-.48,i-.46),.96,.92,fc=face, ec="none"))
            label = f"{value:+.5f}" if 0 < abs(value) < .00005 else f"{value:+.4f}"
            ax.text(x, i, label, ha="center", va="center", fontsize=8.7)
        ax.text(6.51, i, f"{int((gap.loc[m]<0).sum())} / 6", ha="center", va="center",
                color=TEAL, weight="bold")
    for j, title in [(1, "第一次三折验证"), (4.16, "第二次三折验证"), (6.51, "误差更低")]:
        ax.text(j, -.99, title, ha="center", va="center", weight="bold", fontsize=9.5)
    save(fig, "extension_folds")


def blend_results():
    stats = pd.read_csv(SECOND / "nested/summary.csv", index_col="Model").loc[MODELS]
    folds = pd.read_csv(SECOND / "nested/fold_metrics.csv").pivot(
        index=["repeat","fold"], columns="Model", values="RMSE")
    wins = folds.lt(folds[BASE].min(axis=1), axis=0).sum()
    np.testing.assert_array_equal(wins[MODELS], stats.wins_vs_both)
    table("blend_results", [[(r"\rowcolor{emphrow}" if m == "StackedBlend" else "")+m, *metrics(row),
                              "—" if m in BASE else f"{int(wins[m])}/10"] for m, row in stats.iterrows()])
    fig, (a,b) = plt.subplots(1, 2, figsize=(7.45,2.58), layout="constrained")
    fig.get_layout_engine().set(wspace=.07)
    vals = stats.RMSE.sort_values()
    colors = [TEAL if "Blend" in m else INK if m in BASE else MID for m in vals.index]
    for i, (m, v) in enumerate(vals.items()):
        a.plot([1.24, v], [i,i], lw=1.5, c=colors[i])
        a.scatter(v,i,c=colors[i],s=29,zorder=3)
        a.text(v+.0018,i,f"{v:.4f}",va="center",fontsize=8.2,color=colors[i])
    a.set(yticks=range(len(vals)), yticklabels=vals.index, ylim=(6.5,-.5),
          xticks=[1.24,1.26,1.28], xlim=(1.24,1.297), xlabel="平均折外 RMSE")
    names = pd.read_csv(HERE.parent / "data/drug_metadata.csv",index_col="DRUG_ID").DRUG_NAME
    drugs = pd.read_csv(SECOND / "nested/per_drug_summary.csv", index_col="DRUG_ID")
    change = (drugs.ElasticNet - drugs.StackedBlend).sort_values(ascending=False)
    np.testing.assert_allclose(change.mean(), stats.loc["ElasticNet","RMSE"]-stats.loc["StackedBlend","RMSE"])
    b.barh(range(6),change,color=TEAL,height=.49)
    for i, v in enumerate(change):
        b.text(v+.001,i,f"{v:.4f}",va="center",fontsize=8.2)
    b.set(yticks=range(6),yticklabels=names.loc[change.index],ylim=(5.5,-.5),
          xticks=[0,.01,.02,.03,.04],xlim=(0,.052),xlabel="相对 ElasticNet 的 RMSE 降幅")
    for ax, title in [(a, "各模型的预测误差"), (b, "加权集成对各药物的改善")]:
        ax.grid(axis="x",color=GRID,lw=.55)
        ax.set_title(title,loc="left",color=INK,weight="bold",fontsize=10,pad=6)
        ax.tick_params(axis="y",labelsize=8.5)
    save(fig,"extension_blend")


def excerpt():
    code = (SECOND.parent / "round2.py").read_text(encoding="utf-8")
    start = code.index("    order=['ElasticNet'")
    end = code.index("    choices['UniformBlend']", start)
    original = textwrap.dedent(code[start:end])
    # 为纸面列宽重新换行，核对摘录与源文件的语法树完全一致。
    formatted = """\
order = ['ElasticNet', 'SparseENet', 'TissueENet', 'DualRidge']
Z = np.column_stack([oof[json.dumps(choices[m], sort_keys=True)] for m in order])
target = y.loc[tr, drug].to_numpy(dtype=float)
prior = np.array([.5, .2, .1, .2])
opt = minimize(
    lambda w: np.mean((target - Z @ w)**2) / np.var(target)
              + .05 * np.sum((w - prior)**2),
    prior, method='SLSQP', bounds=[(0., 1.)] * 4,
    constraints=[dict(type='eq', fun=lambda w: w.sum() - 1)],
    options=dict(ftol=1e-10, maxiter=500))
assert opt.success
choices['StackedBlend'] = dict(models=order, weights=opt.x.tolist())
"""
    assert ast.dump(ast.parse(original)) == ast.dump(ast.parse(formatted))
    (HERE / "snippets/blend.py").write_text(formatted, encoding="utf-8")


if __name__ == "__main__":
    verify_second()
    seed_results()
    outer_folds()
    blend_results()
    excerpt()
