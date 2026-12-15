"""Read-only adapters for the project's actual validation and checkpoint interfaces."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
    os.environ[key] = "1"
import numpy as np
from PIL import Image
import torch
import dgaf_deim  # registers the real local model, without invoking training
import tinyperson_dataset
from engine.core import YAMLConfig
from tinyperson_evaluation import merge_tiles


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--dataset", choices=["visdrone", "tinyperson"], default="visdrone")
    p.add_argument("--image-ids", nargs="+", type=int, help="Original COCO image IDs, not tile IDs")
    p.add_argument(
        "--list-images", action="store_true", help="List GT-based candidates; no model inference"
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--roi",
        type=float,
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Display crop in original pixels; does NOT crop inference input",
    )
    p.add_argument("--no-render", action="store_true")
    p.add_argument(
        "--renderer-python",
        default=sys.executable,
        help="Python with matplotlib; may equal inference Python",
    )
    p.add_argument("--dpi", type=int, default=180)
    return p


def config_path(dataset, label):
    return ROOT / "configs" / dataset / f"{label}.yml"


def config(dataset, label):
    cfg = YAMLConfig(str(config_path(dataset, label)))
    assert (
        cfg.yaml_cfg["HGNetv2"]["pretrained"] is False
    ), "Offline construction requires pretrained:false"
    assert cfg.yaml_cfg["remap_mscoco_category"] is False
    assert cfg.yaml_cfg["eval_spatial_size"] == [1024, 1024]
    return cfg


class ValidationData:
    def __init__(self, dataset):
        self.dataset = dataset
        cfg = config(dataset, "A0")
        v = cfg.yaml_cfg["val_dataloader"]["dataset"]
        self.folder = resolve(v["img_folder"])
        self.ann_path = resolve(
            v["ann_file"] if dataset == "visdrone" else cfg.yaml_cfg["tinyperson"]["val_original"]
        )
        self.data = read(self.ann_path)
        self.images = {im["id"]: im for im in self.data["images"]}
        self.anns = {iid: [] for iid in self.images}
        for a in self.data["annotations"]:
            self.anns[a["image_id"]].append(a)
        self.categories = {c["id"]: c["name"] for c in self.data["categories"]}
        assert set(self.categories) == set(range(cfg.yaml_cfg["num_classes"]))
        # Reuse the actual validation transform/dataset (including Tiny padding).
        # Do not instantiate a DataLoader, training dataset, optimizer or solver.
        self.loader_dataset = cfg.val_dataloader.dataset
        self.index = {iid: i for i, iid in enumerate(self.loader_dataset.ids)}
        self.tiles = None
        if dataset == "tinyperson":
            self.tiles = read(resolve(v["ann_file"]))
            self.by_source = {iid: [] for iid in self.images}
            for t in self.tiles["images"]:
                self.by_source[t["source_image_id"]].append(t)

    @staticmethod
    def ignored(a):
        return any(a.get(k, False) for k in ("ignore", "iscrowd", "uncertain", "logo"))

    def gt(self, iid):
        result = []
        for a in self.anns[iid]:
            x, y, w, h = a["bbox"]
            if w <= 0 or h <= 0:
                continue
            result.append(
                {
                    "id": a["id"],
                    "label": a["category_id"],
                    "box": [x, y, x + w, y + h],
                    "ignore": self.ignored(a),
                }
            )
        return result

    def image_path(self, iid):
        p = (self.folder / self.images[iid]["file_name"]).resolve()
        assert p.is_relative_to(self.folder.resolve())
        return p

    def candidates(self):
        rows = []
        for iid, im in self.images.items():
            valid = [
                a
                for a in self.anns[iid]
                if not self.ignored(a) and a["bbox"][2] > 0 and a["bbox"][3] > 0
            ]
            areas = [a["bbox"][2] * a["bbox"][3] for a in valid]
            limit = 400 if self.dataset == "tinyperson" else 1024
            rows.append(
                {
                    "id": iid,
                    "file": im["file_name"],
                    "valid": len(valid),
                    "small": sum(a < limit for a in areas),
                    "large": sum(a > 9216 for a in areas),
                }
            )
        return sorted(rows, key=lambda r: (-r["small"], r["id"]))

    def select(self, ids):
        if ids:
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate image IDs")
            if not set(ids) <= set(self.images):
                raise ValueError("IDs must belong to the local validation split")
            return ids, "user-specified original validation IDs"
        rows = self.candidates()
        ids = [rows[0]["id"]]
        if self.dataset == "visdrone":
            ids += [max(rows, key=lambda r: r["large"])["id"], rows[len(rows) // 2]["id"]]
        return (
            list(dict.fromkeys(ids)),
            "GT-only selection: most small objects; VisDrone also most large objects and median small-count image. No prediction-based selection.",
        )

    def roi(self, iid, explicit):
        im = self.images[iid]
        w, h = im["width"], im["height"]
        if explicit:
            x1, y1, x2, y2 = explicit
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                raise ValueError("ROI outside original image")
            return list(explicit)
        # Densest fixed display window, selected from GT centers only.
        ww, hh = min(512, w), min(384, h)
        centers = np.array(
            [
                [(g["box"][0] + g["box"][2]) / 2, (g["box"][1] + g["box"][3]) / 2]
                for g in self.gt(iid)
                if not g["ignore"]
            ]
        )
        if not len(centers):
            return [0, 0, ww, hh]
        choices = []
        for x, y in centers:
            l = np.clip(x - ww / 2, 0, w - ww)
            t = np.clip(y - hh / 2, 0, h - hh)
            n = (
                (centers[:, 0] >= l)
                & (centers[:, 0] < l + ww)
                & (centers[:, 1] >= t)
                & (centers[:, 1] < t + hh)
            ).sum()
            choices.append((int(n), float(l), float(t)))
        _, l, t = max(choices, key=lambda v: v[0])
        return [l, t, l + ww, t + hh]

    @torch.inference_mode()
    def predict(self, model, post, iid, device):
        if self.dataset == "visdrone":
            x, target = self.loader_dataset[self.index[iid]]
            assert tuple(x.shape) == (3, 1024, 1024)
            out = post(
                model(x.unsqueeze(0).to(device)), target["orig_size"].unsqueeze(0).to(device)
            )[0]
            return {k: v.detach().cpu() for k, v in out.items()}
        preds = {}
        tiles = self.by_source[iid]
        for tile in tiles:
            x, target = self.loader_dataset[self.index[tile["id"]]]
            out = post(
                model(x.unsqueeze(0).to(device)), target["orig_size"].unsqueeze(0).to(device)
            )[0]
            preds[tile["id"]] = {k: v.cpu() for k, v in out.items()}
        merged = merge_tiles(
            preds, {"images": tiles}, {"images": [self.images[iid]]}, nms_iou=0.5, max_dets=200
        )
        boxes = []
        for p in merged:
            x, y, w, h = p["bbox"]
            boxes.append([x, y, x + w, y + h])
        return {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "scores": torch.tensor([p["score"] for p in merged]),
            "labels": torch.tensor([p["category_id"] for p in merged], dtype=torch.int64),
        }


def load_model(dataset, label, device):
    cfg = config(dataset, label)
    checkpoint = resolve(cfg.yaml_cfg["output_dir"]) / "best.pth"
    payload = torch.load(
        checkpoint, map_location="cpu", weights_only=False
    )  # trusted local training checkpoint only
    model = cfg.model.eval()
    model.load_state_dict(payload["ema"]["module"], strict=True)
    epoch = int(payload["last_epoch"]) + 1
    record = checkpoint.with_name("best_val_metrics.json")
    if record.exists():
        assert (
            epoch == read(record)["epoch"] + 1
        ), "Selected checkpoint and validation record differ."
    del payload
    info = {
        "label": label,
        "config": str(config_path(dataset, label)),
        "config_sha256": sha(config_path(dataset, label)),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha(checkpoint),
        "epoch_1based": epoch,
        "weights": "EMA, strict=True",
    }
    return model.to(device), cfg.postprocessor.eval().to(device), info


def setup(args, figure):
    os.chdir(ROOT)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = ValidationData(args.dataset)
    if args.list_images:
        print(json.dumps(data.candidates()[:30], ensure_ascii=False, indent=2))
        return None
    if args.dpi < 60:
        raise ValueError("dpi must be >=60")
    ids, selection = data.select(args.image_ids)
    out = (
        args.out
        or ROOT / "paper_figures" / f"{figure}_{args.dataset}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    )
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "figure": figure,
        "dataset": args.dataset,
        "selection": selection,
        "image_ids": ids,
        "annotation": str(data.ann_path),
        "annotation_sha256": sha(data.ann_path),
        "torch": str(torch.__version__),
        "precision": "FP32",
        "device": args.device,
        "models": {},
        "samples": [],
        "new_AP_evaluation": False,
        "source_sha256": {
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                ROOT / "modules/dgaf.py",
                ROOT / "dgaf_deim.py",
                ROOT / "engine/deim/postprocessor.py",
                Path(__file__),
            ]
        },
    }
    return data, ids, out, manifest


def finish(args, out, manifest):
    manifest["complete"] = True
    write(out / "manifest.json", manifest)
    if not args.no_render:
        subprocess.run(
            [
                args.renderer_python,
                str(ROOT / "paper_visualization/render.py"),
                str(out / "manifest.json"),
                "--dpi",
                str(args.dpi),
            ],
            check=True,
        )
    print(f"VISUALIZATION_COMPLETE {out}", flush=True)


def release(model, post):
    del model, post
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
