"""Train or validate the inputs of a whole-image or crop-based VisDrone run."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import torch
from filelock import FileLock

import dgaf_deim  # register DGAFDEIM
import s3c_deim  # register the supplementary model
from engine.core import YAMLConfig
from engine.misc import dist_utils
from visdrone_full_run_solver import VisDroneFullSolver
from visdrone_run_support import write_json

ROOT = Path(__file__).resolve().parent
WEIGHTS = Path("weights/deim_dfine_hgnetv2_n_coco_160e.pth")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect_data(cfg):
    manifests = {}
    names = {}
    for split in ("train", "val"):
        ds = cfg[split + "_dataloader"]["dataset"]
        ann = Path(ds["ann_file"])
        folder = Path(ds["img_folder"])
        data = json.loads(ann.read_bytes())
        classes = {cat["id"]: cat["name"] for cat in data["categories"]}
        from prepare_visdrone import NAMES

        if classes != dict(enumerate(NAMES)) or cfg["remap_mscoco_category"]:
            raise ValueError("VisDrone data must use the ten contiguous labels 0..9")
        images = data["images"]
        ids = {im["id"] for im in images}
        names[split] = {im["file_name"] for im in images}
        crop = ds["transforms"]["ops"][0]["type"] == "VisDroneTrainCrop1024"
        count = 548 if split == "val" else (3235 if crop else 6471)
        if len(images) != count or len(ids) != count or len(names[split]) != count:
            raise ValueError(f"Expected {count} distinct {split} images")
        for name in names[split]:
            if not (folder / name).is_file():
                raise FileNotFoundError(folder / name)
        if any(
            a["image_id"] not in ids or a["category_id"] not in classes for a in data["annotations"]
        ):
            raise ValueError("Unknown image or class in " + str(ann))
        manifests[split] = {
            "sha256": sha(ann),
            "images": count,
            "annotations": len(data["annotations"]),
        }
    if names["train"] & names["val"]:
        raise ValueError("Split leakage detected")
    return manifests


def smoke(solver):
    """Run the paper loss on one real training batch. No optimizer step."""
    solver.train()
    loader = solver.train_dataloader
    loader.set_epoch(0)
    x, labels = next(iter(loader))
    targets = [{k: v.to(solver.device) for k, v in sample.items()} for sample in labels]
    model = solver.model.train()
    criterion = solver.criterion.train()
    calls = []
    hooks = []
    for name, module in model.named_modules():
        if type(module).__name__ in ("TAQS", "DGAF", "SampledScaleCalibration"):
            hooks.append(
                module.register_forward_hook(lambda m, inputs, out: calls.append(type(m).__name__))
            )
    try:
        pred = model(x.to(solver.device), targets=targets)
        loss = sum(
            criterion(
                pred, targets, epoch=0, step=0, global_step=0, epoch_step=len(loader)
            ).values()
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        loss.backward()
        if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise FloatingPointError("Non-finite gradient")
        for block in getattr(model.encoder, "dgaf", {}).values():
            if block.refine[-1].weight.grad.abs().sum().item() == 0:
                raise RuntimeError("No DGAF residual gradient")
        if bool(model.decoder.taqs is not None) != ("TAQS" in calls):
            raise RuntimeError("TAQS execution differs from configuration")
        if calls.count("DGAF") != len(getattr(model.encoder, "dgaf", {})):
            raise RuntimeError("Missing DGAF call")
    finally:
        for h in hooks:
            h.remove()
    with torch.no_grad():
        xval, _ = next(iter(solver.val_dataloader))
        boxes = model.eval()(xval.to(solver.device))["pred_boxes"]
        if not torch.isfinite(boxes).all():
            raise FloatingPointError("Invalid evaluation boxes")
    print("SMOKE_OK", tuple(x.shape), float(loss.detach()), calls, tuple(boxes.shape))


def fit(config, settings, out, weights, plan, args):
    old = None
    if args.resume:
        if json.loads((out / "experiment.json").read_text(encoding="utf-8"))["protocol"] != plan:
            raise ValueError("Settings or inputs changed since the last run")
        old = torch.load(out / "last.pth", map_location="cpu", weights_only=False)
        if (
            old["checkpoint_role"] != "resume_state_after_native_reload"
            or old["last_epoch"] + 1 >= settings["epoches"]
        ):
            raise ValueError("Invalid or completed run")
        rows = [
            json.loads(s)["epoch"] for s in (out / "log.txt").read_text().splitlines() if s.strip()
        ]
        if rows != list(range(old["last_epoch"] + 1)):
            raise ValueError("Checkpoint and log disagree")
        if old["last_epoch"] >= 0 and not (out / "best_stg1.pth").is_file():
            raise FileNotFoundError("Missing best_stg1.pth for the native reload")
        (out / "pause.request").unlink(missing_ok=True)
    else:
        if any(
            (out / n).exists()
            for n in ("experiment.json", "last.pth", "best.pth", "log.txt", "pause.request")
        ):
            raise FileExistsError("Existing run. Use --resume only for an interrupted run.")
        write_json(out / "experiment.json", {"protocol": plan})
    cfg = YAMLConfig(
        str(config),
        output_dir=str(out),
        device=args.device,
        resume=str(out / "last.pth") if old else None,
        tuning=None if old else str(weights),
    )
    solver = VisDroneFullSolver(cfg)
    solver._resume_payload = old
    solver._completed = old["last_epoch"] + 1 if old else 0
    if old:
        ctl = old["run_control"]
        for attr in ("best_record", "plateau_anchor", "plateau_epochs"):
            setattr(solver, "_" + attr, ctl[attr])
        del old
    try:
        solver.fit()
        stage = "complete" if solver._completed == settings["epoches"] else "paused"
        solver.write_progress(stage, solver._completed - 1)
        print("RUN_" + stage.upper(), out)
    finally:
        if getattr(solver, "writer", None):
            solver.writer.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/visdrone/HQD.yml"))
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    mode = p.add_mutually_exclusive_group()
    for x in ("check-only", "smoke-check", "resume"):
        mode.add_argument("--" + x, action="store_true")
    args = p.parse_args()
    os.chdir(ROOT)
    cfg = YAMLConfig(str(args.config)).yaml_cfg
    if cfg["num_classes"] != 10 or cfg["HGNetv2"]["pretrained"]:
        p.error("Use a VisDrone YAML with local COCO initialization")
    out = Path(cfg["output_dir"]).resolve()
    if not out.is_relative_to(ROOT / "runs"):
        p.error("Choose an output directory inside runs/")
    plan = {
        "config": cfg,
        "seed": cfg["seed"],
        "weights": sha(args.weights),
        "data": inspect_data(cfg),
    }
    print("PREFLIGHT_OK", plan["data"], plan["weights"], flush=True)
    if args.check_only:
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        p.error("Use one process for these experiments")
    dist_utils.setup_distributed(seed=cfg["seed"])
    try:
        if args.smoke_check:
            with TemporaryDirectory() as tmp:
                solver = VisDroneFullSolver(
                    YAMLConfig(
                        str(args.config),
                        device=args.device,
                        output_dir=tmp,
                        tuning=str(args.weights),
                    )
                )
                try:
                    smoke(solver)
                finally:
                    if getattr(solver, "writer", None):
                        solver.writer.close()
            return
        out.mkdir(parents=True, exist_ok=True)
        with FileLock(str(out / "run.lock"), timeout=0):
            fit(args.config, cfg, out, args.weights, plan, args)
    finally:
        dist_utils.cleanup()


if __name__ == "__main__":
    main()
