# UAV-DEIM 中文使用说明

[English](README.md) · [复现实验细节](docs/reproduction.md) · [配置目录](configs)

本仓库对应论文 *High-resolution features and detail-guided cross-scale fusion for small object detection in UAV imagery*。论文中的最终模型是 **HQD，即 DEIM-D-FINE-N 加 HR-P3、TAQS 和原版双分支 DGAF**。

| 配置 | 启用的模块 | VisDrone 验证 AP | 小目标 AP | TinyPerson 独立测试 AP50,tiny |
| --- | --- | ---: | ---: | ---: |
| A0 | 基线 | 27.151 | 18.011 | 38.989 |
| Q | TAQS | 27.250 | 17.938 | 39.152 |
| HQ | HR-P3、TAQS | 29.563 | 21.088 | 43.607 |
| HQD | HR-P3、TAQS、DGAF | 30.393 | 21.436 | 44.781 |

数值单位为百分比。VisDrone 全量主表采用 56 轮训练中验证集总体 AP 最高的 EMA 权重，Q 对应同一随机种子的第二次训练。TinyPerson 按验证集 AP50,tiny 选择权重，训练 30 轮，测试集只用于选定权重后的评估。两个数据集分别训练。

## 在 Windows 上使用

先在代码根目录打开 PowerShell，使用 Python 3.11。已有匹配的 PyTorch 环境时，可直接进行离线代码检查。新环境按下列命令安装，CPU 自检可将 cu124 换为 cpu。

```powershell
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install -r requirements-extras.txt
python -m unittest discover -s tests -v
```

最后一条不需要数据集或预训练权重。使用已有 Conda 环境时，先用 `python -c "import sys; print(sys.executable)"` 核实解释器。也可以给 `run.ps1` 传入 `-Python` 和指定解释器的路径。

## 准备数据

1. 参照[复现指南](docs/reproduction.md)将 DEIM-D-FINE-N 的 COCO 预训练权重放在 `weights/deim_dfine_hgnetv2_n_coco_160e.pth`。
2. 将 VisDrone2019-DET-train 和 VisDrone2019-DET-val 原目录放在 `dataset/visdrone/`，运行 `python prepare_visdrone.py`。已有相同 0–9 类别映射的完整 COCO 标注时，使用 `python prepare_visdrone.py --from-coco`。
3. 需要 TinyPerson 时，把两份 Parquet 文件放进 `dataset/tinyperson/downloads/`，依次运行 `python import_tinyperson_parquet.py` 和 `python prepare_tinyperson.py`。

## 启动训练

```powershell
.\run.ps1 -Dataset visdrone -Variant HQD -Action Check
.\run.ps1 -Dataset visdrone -Variant HQD -Action Smoke
.\run.ps1 -Dataset visdrone -Variant HQD -Action Train
```

Check 检查文件和配置，Smoke 检查真实前反向，Train 开始正式训练。将 HQD 替换为 A0、Q 或 HQ 可运行对应消融。改成 `-Dataset tinyperson` 运行 TinyPerson。补充实验单独使用 `-Dataset visdrone_crop`，不得与全量整图主表混用。

在其他 PowerShell 窗口运行 `.\run.ps1 -Dataset visdrone -Variant HQD -Action Pause` 请求轮末暂停。看到 RUN_PAUSED 后再关窗口。恢复时用 Resume。保持训练窗口开启，避免电脑休眠。依赖、权重和数据齐全后，训练可离线运行。

```powershell
.\run.ps1 -Dataset visdrone -Variant HQD -Action Validate
.\run.ps1 -Dataset tinyperson -Variant HQD -Action Test
```

训练结果保存在 `runs/数据协议/模型简称/`。优先查看 `best_val_metrics.json` 和 `log.txt`。独立复评读取 `best.pth`，断点恢复读取 `last.pth`。评估 JSON 中的指标为 0 到 1 的小数，乘以 100 得百分比。请仅加载可信来源的权重。

VisDrone 训练记录与统一关闭 TF32 的逐类复评采用不同的数值设置。HQD 的 30.393% 与 30.404% 分别对应论文表 2 和表 4。TinyPerson 的本地验证与独立测试也需分开报告。详见[复现说明](docs/reproduction.md)。
