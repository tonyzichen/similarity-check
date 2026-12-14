# 在 Google Colab 重新训练试题重复度模型

按顺序将下面每个代码块复制到独立的 Colab 代码单元。三组实验共用仓库固定的 `data/splits` 和随机种子 `42`。原始数据和划分文件保留在 Colab 的 `/content/similarity-check`。三组实验目录和 `comparison/` 直接放在 `/content/drive/MyDrive/similarity-check` 下。

## 1. 开启 GPU，挂载 Google Drive

在 Colab 的「运行时 → 更改运行时类型」中选择 GPU 硬件加速器。普通和加权 RoBERTa 使用 GPU，传统基线使用 CPU。Colab 的运行时可能被回收，续训步骤见第 7 节。[Colab FAQ](https://research.google.com/colaboratory/faq.html#resource-limits)

```python
from google.colab import drive

drive.mount("/content/drive")
```

## 2. 获取代码和数据

请将仓库克隆到 `/content/similarity-check`，例如：

```python
REPO_URL = ""  # 填写你的仓库地址
!git clone {REPO_URL} /content/similarity-check
```

同一运行时已有 `/content/similarity-check` 时，跳过克隆单元。

## 3. 设置结果目录与依赖

开始全新实验前，请确认 Drive 上的结果目录为空。此单元首次运行时记录当前 Git 提交，续训时使用已记录的提交。`BASELINE_DIR` 是传统基线的结果目录名，首次运行用默认值。

```python
import os
import subprocess
from pathlib import Path

BASELINE_DIR = "b1_tfidf_122"
SPLITS = Path("data/splits")
repo = Path("/content/similarity-check")
results_dir = Path("/content/drive/MyDrive/similarity-check")
os.chdir(repo)
results_dir.mkdir(parents=True, exist_ok=True)
commit_file = results_dir / "git_commit.txt"

if commit_file.is_file():
    commit = commit_file.read_text().strip()
    subprocess.run(["git", "checkout", "--detach", commit], check=True)
else:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)
    commit_file.write_text(commit)

print("结果目录", results_dir)
```

```python
%pip install -r requirements.txt
```

检查 PyTorch `>=2.7` 和 CUDA 是否可用。若版本过低，按官方安装页选择适合当前 Colab GPU 的 CUDA 版本，再重新检查。[PyTorch 安装页](https://pytorch.org/get-started/locally/)

```python
import torch
from packaging.version import Version

assert Version(torch.__version__) >= Version("2.7"), "需要 PyTorch 2.7 或更高版本"
assert torch.cuda.is_available(), "CUDA 不可用，请检查 Colab 的硬件加速器设置"
print("PyTorch", torch.__version__, "GPU", torch.cuda.get_device_name(0))
```

## 4. 核对固定数据划分

仓库已包含训练、验证和测试划分，分别有 411,268、51,626 和 51,011 个题对。直接复用这些文件即可重跑原实验，无需执行 `prepare.py`。

```python
for split in ("train", "val", "test"):
    path = SPLITS / f"{split}.csv"
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"缺少数据或文件为空：{path}")
```

## 5. 分别运行三组训练

两组 RoBERTa 均从同一预训练基座独立初始化，采用 5 轮、batch size 8、梯度累积 4、最大长度 256 和学习率 `2e-5`。仓库中的本地基座目录没有权重，训练脚本会按模型 ID 从 Hugging Face 下载权重并缓存到 Colab 本地。[HFL 模型页](https://huggingface.co/hfl/chinese-roberta-wwm-ext)

训练命令使用 `!python -u`，方便在单元运行期间查看日志和进度。

### 5.1 本实验 · 普通交叉熵微调

```python
!python -u train.py \
  --splits "{SPLITS}" \
  --model hfl/chinese-roberta-wwm-ext \
  --output "{results_dir}/e5_122" \
  --epochs 5 --batch-size 8 --accum 4 --max-length 256 --lr 2e-5 --seed 42
```

### 5.2 传统基线 · 字符 TF-IDF + 逻辑回归

```python
!python -u baseline.py \
  --splits "{SPLITS}" \
  --output "{results_dir}/{BASELINE_DIR}" \
  --seed 42
```

### 5.3 加权交叉熵微调

训练脚本用训练集中负类与正类的数量之比作为正类权重。

```python
!python -u train.py \
  --splits "{SPLITS}" \
  --model hfl/chinese-roberta-wwm-ext \
  --output "{results_dir}/e5_122_weighted" \
  --epochs 5 --batch-size 8 --accum 4 --max-length 256 --lr 2e-5 --seed 42 \
  --weighted
```

## 6. 汇总三组结果

三组都生成 `test_metrics.json` 后，运行汇总单元。脚本用本地划分核对预测和指标，在 Drive 的 `comparison/` 写入 `comparison.csv`、`comparison.json`、训练曲线、混淆矩阵、PR 曲线和按关系分类的准确率图。

```python
for run in ("e5_122", BASELINE_DIR, "e5_122_weighted"):
    metrics = results_dir / run / "test_metrics.json"
    if not metrics.is_file() or metrics.stat().st_size == 0:
        raise ValueError(f"尚未完成 {run}，请先运行对应的训练单元")

!python -u summarize.py \
  --splits "{SPLITS}" \
  --runs "{results_dir}/e5_122" "{results_dir}/{BASELINE_DIR}" "{results_dir}/e5_122_weighted" \
  --output "{results_dir}/comparison"
```

| Drive 结果目录下的文件夹 | 主要产物 |
| --- | --- |
| `e5_122/`、`e5_122_weighted/` | 最佳模型 `best/`、断点 `checkpoint.pt`、训练记录 `history.json`、测试指标、预测与错例 |
| `b1_tfidf_122/` | `model.joblib`、验证和测试指标、预测与错例 |
| `comparison/` | 对比表和图表 |

每组结果里的 `data_manifest.json` 记录输入划分的文件大小及 SHA-256。测试预测与错例是包含题目文本的评估产物，原始 `train.csv`、`val.csv` 和 `test.csv` 仍放在 Colab 本地。

## 7. 断线后续训

1. 如果 Colab 分配了新运行时，重新启用 GPU、挂载 Drive 和克隆仓库。同一运行时可以沿用已经挂载的 Drive 和本地仓库。
2. 重新执行第 3 节。目录设置单元会从 Drive 上的 `git_commit.txt` 恢复原 Git 提交，并继续使用同一结果路径。安装依赖后核对本地划分。
3. 普通或加权 RoBERTa 中断时，原样重跑对应的第 5.1 或第 5.3 节命令。有 `checkpoint.pt` 时，脚本从最后一次保存的完整 epoch 之后继续，中断的 epoch 会重跑。续训使用相同的输出路径、训练参数、划分内容和 CUDA 设备类型。
4. 传统基线需要从头重跑。若原基线目录已有文件，把第 3 节的 `BASELINE_DIR` 改成新的名字，例如 `"b1_tfidf_122_retry1"`，重新执行目录设置单元，再运行第 5.2 节。第 6 节会读取新目录。

续训时可以跳过已完成的训练单元。
