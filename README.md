# UAV-DEIM

[中文说明](README.zh-CN.md) · [Reproduction guide](docs/reproduction.md) · [Configuration files](configs) · [Citation](CITATION.cff)

Research code for **High-resolution features and detail-guided cross-scale fusion for small object detection in UAV imagery** by Yiming Luo and Lihong Li.

The detector extends [DEIM-D-FINE-N](https://github.com/Intellindust-AI-Lab/DEIM) with a stride-8 feature pathway (HR-P3), target-area query selection (TAQS), and detail-guided alignment fusion (DGAF). The full model uses both P5 → P4 and P4 → P3 fusion sites. Training and evaluation retain the distinction between whole-image VisDrone inputs and tiled TinyPerson inputs.

![HQD detector with three scales and 300 queries](docs/architecture.png)

## Results

The table uses the checkpoints selected by validation AP on VisDrone and by validation AP50,tiny on TinyPerson. Each dataset has its own training runs. All accuracy values are percentages.

| Variant | HR-P3 | TAQS | DGAF | VisDrone val AP | AP50 | APs | TinyPerson val AP50,tiny | TinyPerson test AP50,tiny |
| --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| A0 | – | – | – | 27.151 | 45.911 | 18.011 | 26.895 | 38.989 |
| Q | – | ✓ | – | 27.250 | 46.181 | 17.938 | 28.028 | 39.152 |
| HQ | ✓ | ✓ | – | 29.563 | 48.267 | 21.088 | 35.456 | 43.607 |
| **HQD** | ✓ | ✓ | ✓ | **30.393** | **49.388** | **21.436** | **36.407** | **44.781** |

The full VisDrone protocol uses 6,471 training and 548 validation images, 1024 × 1024 inputs and 56 epochs. Q denotes the second run at seed 0. The first is available as `Q_first.yml`. The TinyPerson results use a local, non-dense mirror split with 570 training, 176 validation and 786 held-out test images. These are local evaluations. The conditional contribution of DGAF is the comparison of HQD with HQ. The comparison with A0 measures the combined change.

## Quick start

Use Python 3.11 and run commands from the repository root. The example uses the CUDA 12.4 builds used in the experiments. For CPU tests, replace `cu124` with `cpu`. Choose compatible wheels for your system from [PyTorch](https://pytorch.org/get-started/previous-versions/).

```bash
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell instead uses .\.venv\Scripts\Activate.ps1
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests construct all 16 model configurations without training data or network access. For TinyPerson Parquet import and figure rendering, also install `python -m pip install -r requirements-extras.txt`.

### Train and evaluate

Follow the [data and checkpoint instructions](docs/reproduction.md) first. The COCO initialization file is separate from a trained detector. No training images, model weights, or private experiment logs are included.

```bash
# Full VisDrone
python prepare_visdrone.py
python train_visdrone.py --config configs/visdrone/HQD.yml --smoke-check
python -u train_visdrone.py --config configs/visdrone/HQD.yml
python evaluate.py --config configs/visdrone/HQD.yml

# TinyPerson
python import_tinyperson_parquet.py --input-dir dataset/tinyperson/downloads
python prepare_tinyperson.py
python train_tinyperson.py --variant HQD --smoke-check
python -u train_tinyperson.py --variant HQD
python evaluate.py --config configs/tinyperson/HQD.yml --split test
```

Smoke checks run a training forward pass, backpropagation and a validation forward pass without updating model weights. Each experiment writes into its own directory under `runs/`. A separate evaluation defaults to the selected EMA weights in `best.pth`.

## Where to find the implementation

| Component | Entry point |
| --- | --- |
| HR-P3 | [Three-scale configuration](configs/visdrone/HQ.yml), [backbone](engine/backbone/hgnetv2.py), [hybrid encoder](engine/deim/hybrid_encoder.py) |
| TAQS | [Area-based scoring](modules/taqs.py), [decoder candidate selection](engine/deim/dfine_decoder.py) |
| DGAF | [Sampling and residual paths](modules/dgaf.py), [encoder integration](dgaf_deim.py) |
| Original training objective | [DEIM criterion](engine/deim/deim_criterion.py) |
| Whole-image training | [VisDrone runner](train_visdrone.py), [stage transitions](visdrone_full_run_solver.py) |
| TinyPerson | [Tiles](tinyperson_dataset.py), [weight transfer](pyramid_transfer.py), [merge and metrics](tinyperson_evaluation.py) |
| Supplementary experiments | [Half-sample configurations](configs/visdrone_crop), [online crop](engine/data/transforms/visdrone_target_crop.py), [S3C](modules/s3c.py) |
| Measurements and figures | [Evaluation](evaluate.py), [benchmark](benchmark.py), [paper panels](render_paper.py) |

![DGAF sampling, gated difference and residual](docs/dgaf.png)

## Attribution

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for upstream attribution, and the [vendored evaluator license](third_party/tinyperson/LICENSE) for the TinyPerson evaluation code. We thank the authors of DEIM, D-FINE, RT-DETR, VisDrone and PointTinyBenchmark. The manuscript title and authors are recorded in [CITATION.cff](CITATION.cff).
