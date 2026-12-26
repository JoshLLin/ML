"""检查数据与当前 Python 内核。默认不安装软件、不运行 Notebook。"""
import argparse
import gzip
import hashlib
import importlib
import os
from pathlib import Path
import subprocess
import sys
import venv
import zlib
from importlib import metadata

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
REQUIREMENTS = ROOT / "requirements.txt"

# 对原始字节做校验，压缩和未压缩的表达矩阵使用同一个摘要。
DIGESTS = {
    "cell_metadata.csv": "52f9a3961959c6ca452a53c00f1798b8a944f653600fc770b5269a99513c070b",
    "drug_metadata.csv": "745dade7d50436a145bf5ad9c6922c4538e806a5f951c9029af40d06cf8b72ec",
    "drug_response.csv": "82780a8b7fde45478e692b679c5535d07d0dc427a3dca98ad1962bb53f659f08",
    "expression_matrix.csv": "2bd2c474e40ef560e8b4e62b44a959eeeed6302966f3219f9b7e523201704e43",
    "gene_metadata.csv": "fb66039e03904d8a29ef9a4d8d3003aa5a3c7747e72ff5b9bb28f7f9b1d39a91",
}


def check_data():
    ok = (ROOT / "final.ipynb").is_file()
    if not ok:
        print("[缺少] final.ipynb")
    for name, expected in DIGESTS.items():
        path = ROOT / "data" / name
        if name == "expression_matrix.csv" and not path.is_file():
            path = path.with_suffix(".csv.gz")
        try:
            digest = hashlib.sha256()
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError("内容与课程原件不一致")
            print(f"[通过] data/{path.name}")
        except (OSError, EOFError, ValueError, zlib.error) as error:
            print(f"[数据异常] data/{path.name}  {error}")
            ok = False
    return ok


def check_deps():
    ok = True
    names = {"scikit-learn": "sklearn", "ipython": "IPython"}
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        package, expected = line.split("==")
        try:
            version = metadata.version(package)
            importlib.import_module(names.get(package, package))
            if version.split("+")[0] == expected:
                print(f"[通过] {package} {version}")
            else:
                print(f"[版本差异] {package} {version}，原实验使用 {expected}")
        except metadata.PackageNotFoundError:
            print(f"[缺少] {package}")
            ok = False
        except Exception as error:
            print(f"[导入失败] {package}  {error}")
            ok = False
    if not ok:
        return False
    try:
        import numpy as np
        import torch
        from sklearn.feature_selection import f_regression
        from scipy.stats import spearmanr
        from matplotlib.figure import Figure

        # 用微型合成输入测试实际运算，不读取监督标签或拟合模型。
        values, targets = np.array([1., 2., 3.]), np.array([1., 3., 2.])
        f_regression(values[:, None], targets)
        spearmanr(values, targets)
        Figure().subplots().plot([0, 1])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x = torch.ones((2, 2), device=device)
        if (x @ x).sum().item() != 8:
            raise RuntimeError("矩阵乘法结果异常")
        if device == "cuda":
            print(f"[通过] {torch.cuda.get_device_name(0)}，CUDA {torch.version.cuda}")
        else:
            print("[通过] CPU 可运行。本环境未启用 CUDA，全量训练耗时会较长。")
    except Exception as error:
        print(f"[运算失败] {error}")
        return False
    return True


def setup():
    """只在仓库的独立虚拟环境里安装依赖。"""
    if sys.version_info[:2] not in {(3, 11), (3, 12)}:
        raise RuntimeError("自动准备环境请使用 Python 3.11 或 3.12（推荐 3.12）。")
    print("正在准备项目独立环境，首次安装需要联网。", flush=True)
    if not PYTHON.is_file():
        venv.create(ENV, with_pip=True)
    pip = [str(PYTHON), "-m", "pip", "install", "--timeout", "90"]
    if sys.platform in {"win32", "linux"}:
        subprocess.run(pip + ["torch==2.5.1", "--index-url",
                              "https://download.pytorch.org/whl/cpu"], check=True)
    subprocess.run(pip + ["-r", str(REQUIREMENTS)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--start", action="store_true", help="必要时安装依赖，检查通过后打开 JupyterLab")
    actions.add_argument("--setup", action="store_true", help="准备项目的 .venv 并检查，不打开浏览器")
    args = parser.parse_args()
    if (args.start or args.setup) and PYTHON.is_file() and Path(sys.prefix).resolve() != ENV.resolve():
        return subprocess.call([str(PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]])
    print(f"Python {sys.version.split()[0]}  {sys.executable}", flush=True)
    if not check_data():
        print("请重新获取仓库中的对应数据文件。已有本地 CSV 时，先确认它是否与课程原件一致。")
        return 1
    if args.setup or not check_deps():
        if not (args.start or args.setup):
            print("当前环境未通过。可运行 python check_env.py --setup 准备独立环境。")
            return 1
        try:
            setup()
        except subprocess.CalledProcessError:
            print("安装中断。检查网络或上方 pip 报错后，重新运行 python check_env.py --setup。")
            return 1
        if subprocess.call([str(PYTHON), str(Path(__file__).resolve())]):
            return 1
        executable = str(PYTHON)
    else:
        executable = sys.executable
        print("数据和基本运算检查通过。未执行训练。", flush=True)
    if args.start:
        print("正在打开 final.ipynb。关闭 JupyterLab 服务请在此窗口按 Ctrl+C。", flush=True)
        return subprocess.call([executable, "-m", "jupyterlab", "final.ipynb"], cwd=ROOT)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"[失败] {error}")
        sys.exit(1)
