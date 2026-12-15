"""Build group-held-out TinyPerson manifests from COCO annotations.

The current local source is reconstructed from the Parquet mirror;
it has not been verified byte-for-byte against the official raw archive.

Tiles are virtual: no image resampling, no duplication of raw images on disk.
Only training tiles erase ignored or severely truncated objects. Evaluation
uses untouched images and merges detections back to original coordinates.
"""

import argparse
import copy
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent
CATEGORIES = [{"id": 0, "name": "person", "supercategory": "person"}]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for b in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def group_key(name):
    stem = Path(name).stem
    # All frames sharing a video prefix stay together in the local train/val split.
    return re.split(r"_I\d+", stem)[0] if re.search(r"_I\d+", stem) else stem


def positions(length, size, overlap):
    if length <= size:
        return [0]
    return sorted(set(list(range(0, length - size + 1, size - overlap)) + [length - size]))


def canonical(raw, ann_path, split):
    data = json.loads(ann_path.read_text(encoding="utf-8-sig"))
    assert len({im["id"] for im in data["images"]}) == len(data["images"])
    assert len({ann["id"] for ann in data["annotations"]}) == len(data["annotations"])
    anns = defaultdict(list)
    for ann in data["annotations"]:
        anns[ann["image_id"]].append(ann)
    result = {"images": [], "annotations": [], "categories": CATEGORIES}
    pixels, excluded = {}, []
    for im in data["images"]:
        if (
            any(a.get("in_dense_image", False) for a in anns[im["id"]])
            or "dense" in im["file_name"]
        ):
            excluded.append(im["id"])
            continue
        name = Path(im["file_name"])
        candidates = [
            ann_path.parent.parent / split / name,
            raw / split / name,
            ann_path.parent.parent / name,
            raw / name,
        ]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            matches = list(raw.rglob(name.name))
            assert len(matches) == 1, f"Missing or ambiguous image: {name}"
            path = matches[0]
        assert path.resolve().is_relative_to(raw.resolve()), path
        with Image.open(path) as img:
            assert img.size == (im["width"], im["height"]), path
            rgb = img.convert("RGB")
            pixels[im["id"]] = hashlib.sha256(rgb.tobytes()).hexdigest()
        result["images"].append(
            dict(
                im,
                file_name=path.resolve().relative_to(raw.resolve()).as_posix(),
                video_group=group_key(name.name),
            )
        )
        for a in anns[im["id"]]:
            assert a["category_id"] in [1, 2, 0], a
            x, y, w, h = map(float, a["bbox"])
            assert all(math.isfinite(v) for v in [x, y, w, h]) and w > 0 and h > 0
            # Preserve the original coordinates for official evaluation.
            b = dict(
                a,
                id=len(result["annotations"]) + 1,
                category_id=0,
                area=w * h,
                bbox=[x, y, w, h],
                iscrowd=0,
                source_annotation_id=a["id"],
                source_category_id=a["category_id"],
            )
            b["ignore"] = bool(a.get("ignore") or a.get("logo"))
            b["uncertain"] = bool(a.get("uncertain"))
            result["annotations"].append(b)
    assert all(a["image_id"] in {i["id"] for i in result["images"]} for a in result["annotations"])
    return result, pixels, excluded


def subset(data, ids):
    return {
        "categories": CATEGORIES,
        "images": [im for im in data["images"] if im["id"] in ids],
        "annotations": [a for a in data["annotations"] if a["image_id"] in ids],
    }


def tiles(data, size, overlap, train):
    by_image = defaultdict(list)
    for a in data["annotations"]:
        by_image[a["image_id"]].append(a)
    result = {"images": [], "annotations": [], "categories": CATEGORIES}
    coverage = Counter()
    for im in data["images"]:
        for y in positions(im["height"], size, overlap):
            for x in positions(im["width"], size, overlap):
                tid = len(result["images"])
                iw, ih = min(size, im["width"] - x), min(size, im["height"] - y)
                meta = dict(
                    id=tid,
                    file_name=im["file_name"],
                    width=size,
                    height=size,
                    source_image_id=im["id"],
                    corner=[x, y, x + iw, y + ih],
                    content_size=[iw, ih],
                    erase_boxes=[],
                )
                for a in by_image[im["id"]]:
                    ax, ay, aw, ah = a["bbox"]
                    left, top, right, bottom = (
                        max(ax, x),
                        max(ay, y),
                        min(ax + aw, x + iw),
                        min(ay + ah, y + ih),
                    )
                    if right <= left or bottom <= top:
                        continue
                    w, h = right - left, bottom - top
                    box = [left - x, top - y, w, h]
                    ignored = bool(a["ignore"] or a["uncertain"])
                    truncated = w * h / (aw * ah) < 0.5 or min(w, h) < 1
                    if ignored or truncated:
                        if train:
                            meta["erase_boxes"].append(box)
                        # Keep ignored regions visible to annotation audits; native
                        # CocoDetection filters iscrowd entries from positive targets.
                        result["annotations"].append(
                            dict(
                                id=len(result["annotations"]) + 1,
                                image_id=tid,
                                category_id=0,
                                bbox=box,
                                area=w * h,
                                iscrowd=1,
                                ignore=True,
                                source_annotation_id=a["id"],
                            )
                        )
                    else:
                        coverage[a["id"]] += 1
                        result["annotations"].append(
                            dict(
                                id=len(result["annotations"]) + 1,
                                image_id=tid,
                                category_id=0,
                                bbox=box,
                                area=w * h,
                                iscrowd=0,
                                ignore=False,
                                source_annotation_id=a["id"],
                            )
                        )
                result["images"].append(meta)
    positives = [a["id"] for a in data["annotations"] if not (a["ignore"] or a["uncertain"])]
    missed = [aid for aid in positives if not coverage[aid]]
    assert not missed, f"Positive targets never retained in tiles: {missed[:10]}"
    return result


def summarize(data):
    positive = [
        a
        for a in data["annotations"]
        if not (a.get("ignore") or a.get("uncertain") or a.get("iscrowd"))
    ]
    return dict(
        images=len(data["images"]),
        positive_boxes=len(positive),
        ignored_boxes=len(data["annotations"]) - len(positive),
        small_lt32=sum(a["area"] < 32**2 for a in positive),
        tiny_1_to20=sum(1 <= a["area"] <= 20**2 for a in positive),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", default=str(ROOT / "dataset/tinyperson/parquet_raw"))
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    raw = Path(args.raw_root).resolve()
    assert 0 <= args.overlap < args.tile_size and args.tile_size % 32 == 0
    ann_files = {}
    for split in ["train", "test"]:
        matches = list(raw.rglob(f"tiny_set_{split}.json"))
        matches = [p for p in matches if "erase" not in str(p) and "corner" not in str(p)]
        assert len(matches) == 1, f"Need original non-dense COCO annotations for {split}: {matches}"
        ann_files[split] = matches[0]
    train, train_pixels, train_dense = canonical(raw, ann_files["train"], "train")
    test, test_pixels, test_dense = canonical(raw, ann_files["test"], "test")
    assert len(train["images"]) == 746 and len(test["images"]) == 786, "Unexpected dataset version"
    overlap_pixels = set(train_pixels.values()) & set(test_pixels.values())
    assert not overlap_pixels, "Pixel-identical official train/test images require explicit audit"
    groups = defaultdict(list)
    for im in train["images"]:
        groups[im["video_group"]].append(im["id"])
    names = sorted(groups)
    random.Random(args.seed).shuffle(names)
    val_ids = set()
    target = round(len(train["images"]) * 0.2)
    for group in names:
        if len(val_ids) < target:
            val_ids.update(groups[group])
    train_ids = {im["id"] for im in train["images"]} - val_ids
    assert train_ids and val_ids
    # Pixel duplicates must not straddle the local validation boundary either.
    assert not ({train_pixels[i] for i in train_ids} & {train_pixels[i] for i in val_ids})
    splits = {
        "train": subset(train, train_ids),
        "val": subset(train, val_ids),
        "test": test,
        "train_full": train,
    }
    out = ROOT / "dataset/tinyperson/prepared"
    assert not (
        out / "audit.json"
    ).exists(), "Prepared dataset exists; do not silently replace its split"
    audit = {
        "dataset": "TinyPerson-v1 mirror-derived COCO, non-dense; local grouped train/val split",
        "import_audit": str(raw / "import_audit.json"),
        "import_audit_sha256": (
            sha(raw / "import_audit.json") if (raw / "import_audit.json").exists() else None
        ),
        "raw_root": str(raw),
        "seed": args.seed,
        "tile_size": args.tile_size,
        "overlap": args.overlap,
        "source_annotations": {k: {"path": str(v), "sha256": sha(v)} for k, v in ann_files.items()},
        "category_mapping": {"sea_person(1)": 0, "earth_person(2)": 0},
        "val_group_keys": sorted({im["video_group"] for im in splits["val"]["images"]}),
        "train_group_keys": sorted({im["video_group"] for im in splits["train"]["images"]}),
        "test_used_for_tuning": False,
        "pixel_duplicate_leakage": False,
        "official_train_test_shared_video_groups": sorted(
            {im["video_group"] for im in train["images"]}
            & {im["video_group"] for im in test["images"]}
        ),
        "training_ignore_policy": "erase ignore/uncertain/logo and severely truncated fragments; restore retained positives",
        "evaluation_policy": "unmodified images, merge tiles to original images, official Tiny AP with ignore/uncertain and IoD enabled",
        "splits": {},
        "image_sha256": {},
        "prepared_sha256": {},
    }
    for split, data in splits.items():
        tiled = tiles(data, args.tile_size, args.overlap, split in ["train", "train_full"])
        for suffix, content in [("original", data), ("tiles", tiled)]:
            path = out / f"{split}_{suffix}.json"
            write(path, content)
            audit["prepared_sha256"][path.name] = sha(path)
        audit["splits"][split] = {"original": summarize(data), "tiles": summarize(tiled)}
        print(split, audit["splits"][split], flush=True)
    for im in train["images"] + test["images"]:
        audit["image_sha256"][im["file_name"]] = sha(raw / im["file_name"])
    write(out / "audit.json", audit)
    print("TINYPERSON_PREPARED", out, flush=True)


if __name__ == "__main__":
    main()
