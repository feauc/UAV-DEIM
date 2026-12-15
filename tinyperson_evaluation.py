"""Merge virtual tiles and evaluate official TinyPerson AP, in original pixels.

The vendored evaluator retains the official ignore/uncertain and IoD semantics.
AP50_tiny selects checkpoints; this is not COCO AP@[.50:.95]. No MR is invented.
"""

import copy
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torchvision.ops import nms
from pycocotools.coco import COCO
from third_party.tinyperson.cocoeval import COCOeval, Params


def merge_tiles(predictions, tile_data, original_data, nms_iou=0.5, max_dets=200):
    originals = {im["id"]: im for im in original_data["images"]}
    tile_index = {im["id"]: im for im in tile_data["images"]}
    assert set(predictions) == set(tile_index), "Missing/duplicate evaluation tiles"
    grouped = defaultdict(list)
    for tid, pred in predictions.items():
        meta = tile_index[tid]
        boxes, scores, labels = (
            pred["boxes"].cpu().clone(),
            pred["scores"].cpu(),
            pred["labels"].cpu(),
        )
        assert torch.isfinite(boxes).all() and torch.isfinite(scores).all()
        boxes[:, 0::2].clamp_(0, meta["content_size"][0])
        boxes[:, 1::2].clamp_(0, meta["content_size"][1])
        keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]) & (labels == 0)
        boxes, scores = boxes[keep], scores[keep]
        boxes[:, 0::2] += meta["corner"][0]
        boxes[:, 1::2] += meta["corner"][1]
        grouped[meta["source_image_id"]].append((boxes, scores))
    result = []
    for iid in originals:
        parts = grouped[iid]
        boxes = torch.cat([p[0] for p in parts])
        scores = torch.cat([p[1] for p in parts])
        chosen = nms(boxes, scores, nms_iou)[:max_dets]
        for idx in chosen.tolist():
            x1, y1, x2, y2 = boxes[idx].tolist()
            result.append(
                dict(
                    image_id=iid,
                    category_id=0,
                    bbox=[x1, y1, x2 - x1, y2 - y1],
                    score=float(scores[idx]),
                )
            )
    return result


def tiny_metrics(ground_truth, predictions):
    gt = COCO()
    gt.dataset = copy.deepcopy(ground_truth)
    gt.dataset.setdefault("info", {})
    gt.createIndex()
    if predictions:
        dt = gt.loadRes(predictions)
    else:
        dt = COCO()
        dt.dataset = dict(
            images=copy.deepcopy(gt.dataset["images"]),
            annotations=[],
            categories=copy.deepcopy(gt.dataset["categories"]),
        )
        dt.createIndex()
    # The official repository spells this attribute STRANDARD.
    Params.EVAL_STRANDARD = "tiny"
    evaluator = COCOeval(gt, dt, "bbox", ignore_uncertain=True, use_iod_for_ignore=True)
    evaluator.evaluate()
    evaluator.accumulate()
    metrics = {}
    for ti, iou in enumerate(evaluator.params.iouThrs):
        for ai, area in enumerate(evaluator.params.areaRngLbl):
            precision = evaluator.eval["precision"][ti, :, 0, ai, 0]
            valid = precision[precision >= 0]
            metrics[f"AP{round(iou*100)}_{area}"] = float(valid.mean()) if len(valid) else None
            recall = evaluator.eval["recall"][ti, 0, ai, 0]
            metrics[f"AR{round(iou*100)}_{area}"] = float(recall) if recall >= 0 else None
    return metrics


@torch.no_grad()
def evaluate_tiny(model, postprocessor, loader, original_file, device, output_file=None):
    model.eval()
    predictions = {}
    for step, (samples, targets) in enumerate(loader):
        output = model(samples.to(device))
        sizes = torch.stack([t["orig_size"] for t in targets]).to(device)
        results = postprocessor(output, sizes)
        for target, result in zip(targets, results):
            iid = int(target["image_id"].item())
            assert iid not in predictions
            predictions[iid] = {k: v.detach().cpu() for k, v in result.items()}
        if step % 50 == 0:
            print(f"Tiny evaluation tiles: {step+1}/{len(loader)}", flush=True)
    original = json.loads(Path(original_file).read_text(encoding="utf-8"))
    merged = merge_tiles(predictions, loader.dataset.coco.dataset, original)
    if output_file:
        Path(output_file).write_text(json.dumps(merged), encoding="utf-8")
    metrics = tiny_metrics(original, merged)
    print("TINY_METRICS", json.dumps(metrics), flush=True)
    return metrics
