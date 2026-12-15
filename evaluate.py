"""Re-evaluate a trusted best EMA checkpoint in FP32 with TF32 disabled."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

import dgaf_deim
import s3c_deim
import tinyperson_dataset
from engine.core import YAMLConfig
from engine.solver.det_engine import evaluate
from tinyperson_evaluation import evaluate_tiny
from visdrone_run_support import write_json

ROOT = Path(__file__).resolve().parent


def visdrone(cfg, model, post, device):
    summary, evaluator = evaluate(
        model, cfg.criterion.to(device), post, cfg.val_dataloader, cfg.evaluator, device
    )
    bbox = evaluator.coco_eval["bbox"]
    scores = np.asarray(bbox.eval["precision"])
    names = {
        c["id"]: c["name"]
        for c in json.loads(
            Path(cfg.yaml_cfg["val_dataloader"]["dataset"]["ann_file"]).read_bytes()
        )["categories"]
    }
    per_class = {}
    for i, cid in enumerate(bbox.params.catIds):
        p = scores[
            :, :, i, list(bbox.params.areaRngLbl).index("all"), list(bbox.params.maxDets).index(100)
        ]
        valid = p[p >= 0]
        per_class[names[int(cid)]] = float(valid.mean()) if valid.size else None
    vals = summary["coco_eval_bbox"]
    if not np.isclose(
        np.mean([v for v in per_class.values() if v is not None]), vals[0], atol=1e-8
    ):
        raise ValueError("Per-class mean does not match overall AP")
    keys = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl")
    return {**dict(zip(keys, vals)), "per_class_AP": per_class}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/visdrone/HQD.yml"))
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="Trusted local best.pth. Defaults to the config output directory.",
    )
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cfg = YAMLConfig(str(args.config))
    tiny = cfg.yaml_cfg.get("tinyperson")
    if args.split == "test":
        if tiny is None:
            p.error("VisDrone results use validation images only")
        test_file = Path(tiny["test_original"]).with_name("test_tiles.json")
        cfg = YAMLConfig(str(args.config), val_dataloader={"dataset": {"ann_file": str(test_file)}})
    base = Path(cfg.yaml_cfg["output_dir"])
    ckpt = args.checkpoint or base / "best.pth"
    dest = args.output or base / f"evaluation_{args.split}.json"
    if dest.suffix.lower() != ".json":
        p.error("Use a .json output path")
    if dest.exists():
        raise FileExistsError(f"{dest} exists. Select a new --output.")
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = cfg.model
    model.load_state_dict(state["ema"]["module"], strict=True)
    model = model.eval().to(args.device)
    post = cfg.postprocessor.eval().to(args.device)
    if tiny:
        metrics = evaluate_tiny(
            model, post, cfg.val_dataloader, tiny[args.split + "_original"], args.device
        )
    else:
        metrics = visdrone(cfg, model, post, args.device)
    data = {
        "checkpoint": str(ckpt),
        "epoch_1based": int(state["last_epoch"]) + 1,
        "split": args.split,
        "precision": "FP32",
        "tf32": False,
        "units": "fraction",
        "metrics": metrics,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_json(dest, data)
    print(json.dumps(data, indent=2))
    print("Saved", dest)


if __name__ == "__main__":
    main()
