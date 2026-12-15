# Reproducing the experiments

[Repository overview](../README.md) · [中文说明](../README.zh-CN.md)

The Python entry points assume a single process. The published runs used Python 3.11, PyTorch 2.4.1, torchvision 0.19.1, CUDA 12.4 and an NVIDIA GeForce RTX 4060 Laptop GPU with 8 GB. Use the environment instructions in the README. The tested data import used PyArrow 16.1.0 and the figure renderer used Matplotlib 3.9.2. Other builds and hardware can give different results. Run Python with assertions enabled.

## Inputs

Obtain VisDrone2019 DET train and validation data from the [VisDrone project](https://github.com/VisDrone/VisDrone-Dataset). For the TinyPerson experiments, use the [Parquet mirror](https://huggingface.co/datasets/shijli/tinyperson) with the two files shown below. The importer checks the schema, sizes and row counts. A repacked mirror may require a separate conversion.

Download the COCO Nano checkpoint from the [DEIM model table](https://github.com/Intellindust-AI-Lab/DEIM#model-zoo) or its [N checkpoint link](https://drive.google.com/file/d/1ZPEhiU9nhW4M5jLnYOFwTSLQC1Ugf62e/view?usp=sharing). The reference initialization used SHA-256 `8536a97a57bad2951cb4679e8578be225e4a19db678ab568a44e538f4f0fc917`. Only load trusted checkpoints. The training state includes optimizer and random-number-generator objects.

```text
weights/
  deim_dfine_hgnetv2_n_coco_160e.pth
dataset/
  visdrone/
    VisDrone2019-DET-train/
      images/
      annotations/
    VisDrone2019-DET-val/
      images/
      annotations/
  tinyperson/
    downloads/
      train-00000-of-00001.parquet
      test-00000-of-00001.parquet
```

### VisDrone

Run `python prepare_visdrone.py`. The converter sorts image names, uses image and annotation IDs beginning at 1, keeps positive-score labels 1–10 and subtracts 1 from the category ID. The export uses pixel-space COCO xywh boxes. Ignored regions and class 11 are omitted. The training loader removes a zero-height box. Raw training and validation files contain 343,205 and 38,759 boxes respectively. An existing matching COCO export in `dataset/visdrone/annotations` can also be checked with `--from-coco`.

Full training resizes the whole image to 1024 × 1024 with horizontal flipping at probability 0.5. Validation uses the entire image and maps boxes back to original coordinates. COCO AP averages IoU thresholds 0.50 to 0.95, with maxDets 100. The model outputs up to 300 predictions. There is no additional score cutoff or NMS for evaluation.

The supplementary split uses 3,235 training images, stratified by the least frequent class present and the image density bin at seed 0. The conversion produces `instances_train_3235_seed0.json` and a manifest. The loader samples a new target-centered 1024 crop for each training access and clips boxes. The 548 validation images remain unchanged.

### TinyPerson

Run the Parquet importer and tile preparation commands in the README. The reference files occupy 183,053,823 and 279,301,867 bytes. The importer reconstructs COCO metadata from the mirror, including its floating-point boxes. It excludes dense images and merges the two person types into class 0. Training and validation are separated by video group with seed 0.

| Split | Original images | Virtual tiles |
| --- | ---: | ---: |
| Training | 570 | 2,672 |
| Local validation | 176 | 544 |
| Held-out test | 786 | 7,404 |

Tiles are 1024 × 1024 with 128 pixels of overlap. Evaluation merges detections in source coordinates with NMS at IoU 0.50 and a maximum of 200 detections per source image. The evaluator accounts for ignored and uncertain annotations. AP50,tiny evaluates tiny persons at IoU 0.50. The results are specific to the mirror, split and evaluator. Keep prepared data in its original location because the local integrity audit records the resolved raw path.

## Configurations

| Folder | Variants | Epochs | Selection |
| --- | --- | ---: | --- |
| [visdrone](../configs/visdrone) | A0, Q, Q_first, HQ, HQD | 56 | Highest overall validation AP |
| [visdrone_crop](../configs/visdrone_crop) | A0, Q, H, HQ, HQD, P4P3, S3C | 56 | Highest overall validation AP |
| [tinyperson](../configs/tinyperson) | A0, Q, HQ, HQD | 30 | Highest validation AP50,tiny |

Q and Q_first represent two separate runs with the same seed and hyperparameters. They write to distinct folders. The main VisDrone accuracy tables use the second run. The timing table uses the first. H is the HR-P3-only crop comparison. P4P3 retains only the P4 → P3 DGAF connection. S3C is a separate exploratory comparison. Other optional modules imported by the engine are disabled for the main paper runs.

The four main variants use a batch size of two, FP32, AdamW, a base learning rate of 0.0008 and a backbone learning rate of 0.0004. The warm-up lasts 2,000 iterations for VisDrone and 350 for TinyPerson. Each group's minimum and base rates match. There is no learning-rate decay after warm-up.

VisDrone transfers tensors of matching shape. The native second stage starts at epoch 27 by restoring the best checkpoint of epochs 1–26. Its reload policy remains active thereafter. The best validation EMA is captured **before** any subsequent stage reload. TinyPerson transfers the COCO person row and maps P4/P5 weights by scale for three-level models. It uses no stage reload. The YAML switch `DFINETransformer.use_taqs` controls proposal ranking. `DGAFDEIM.dgaf_levels` selects destination levels, with 0 denoting P3 and 1 denoting P4.

## Training and evaluation

```bash
python train_visdrone.py --config configs/visdrone/Q.yml --check-only
python -u train_visdrone.py --config configs/visdrone/Q.yml
python -u train_visdrone.py --config configs/visdrone_crop/H.yml
python -u train_tinyperson.py --variant HQ
```

Each command starts a separate job. To pause a running job, create an empty `pause.request` inside its output folder. Wait for `RUN_PAUSED`, then use the same command with `--resume`. Keep the original inputs and the full run directory. The stage-one checkpoint is needed for the VisDrone second stage. A new run needs a separate output directory. Do not edit an active experiment.

```bash
python evaluate.py --config configs/visdrone/HQD.yml --split val
python evaluate.py --config configs/tinyperson/HQD.yml --split test
```

Use `--checkpoint PATH` for another compatible EMA checkpoint, and `--output PATH.json` to save a new result. Each output JSON uses fractions. Multiply by 100 for the paper tables. VisDrone evaluation exports per-class AP computed from valid precision entries. Re-evaluation disables TF32 for both matrix multiplication and cuDNN. The logged HQD AP is 30.393% and the separate FP32 breakdown is 30.404%. The TinyPerson HQD validation run logged 36.407% AP50,tiny. A separate FP32 check yielded 36.401%. Such differences should be reported with their evaluation settings.

## Cost and visualizations

Run `python benchmark.py` after training A0, Q_first, HQ and HQD on full VisDrone. It measures model and GPU postprocessing latency on CUDA, excluding file decoding, resizing and transfer. It rotates model order across three rounds of 20 warm-up and 50 timed inferences each. The operation count excludes unsupported operators. Archive `runs/benchmark/result.json` before repeating.

For the figure scripts install the extra requirements. The following commands expect the selected model files under their default output directories. The first three commands save predictions or feature tensors. Each output directory must be new. The renderer reads the manifests locally, including paths to validation images.

```bash
python visualize_detection_comparison.py --dataset visdrone --image-ids 375 6 390 --out paper_figures/vis --no-render
python visualize_detection_comparison.py --dataset tinyperson --image-ids 566 --score-threshold 0.20 --out paper_figures/tiny --no-render
python visualize_dgaf_features.py --image-ids 375 --branches P4P3 --out paper_figures/features --no-render
python render_paper.py --vis paper_figures/vis --tiny paper_figures/tiny --features paper_figures/features --curves
python paper_visualization/diagrams.py
```

Omit `--curves` if the four full VisDrone logs are unavailable. Display thresholds of 0.20 and 0.30 only affect qualitative examples. The response plots share a joint 99th-percentile RMS scale for the upsampled feature, the gated difference and the residual. The separate alignment map uses its own scale. Arrows show sampling directions at six times their displacement. Their spacing is four grid cells.
