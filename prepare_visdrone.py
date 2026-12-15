"""Convert VisDrone2019 DET and stratify a seed-0 half split. No image copies."""

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
NAMES = (
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
)
SUBSET = "instances_train_3235_seed0.json"
SEED = 0


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data, pretty=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        data,
        ensure_ascii=False,
        allow_nan=False,
        indent=2 if pretty else None,
        separators=None if pretty else (",", ":"),
    )
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes((text + "\n").encode("utf-8"))
    tmp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspect_split(root, out, split, check_headers=False):
    path = out / f"instances_{split}.json"
    data = json.loads(path.read_bytes())
    images, anns, cats = (data[k] for k in ("images", "annotations", "categories"))
    ids = {im["id"]: im for im in images}
    names = {im["file_name"] for im in images}
    folder = root / f"VisDrone2019-DET-{split}" / "images"
    require(
        len(images) == len(ids) == len(names) == {"train": 6471, "val": 548}[split],
        f"{split}: expected complete split with unique image ids and names",
    )
    require(
        names
        == {p.name for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")},
        f"{split}: image directory differs from COCO file_name list",
    )
    require(
        len(cats) == 10 and {c["id"]: c["name"] for c in cats} == dict(enumerate(NAMES)),
        f"{split}: expected the local VisDrone 0..9 mapping; do not silently remap",
    )
    if check_headers:
        from PIL import Image
    for im in images:
        require(isinstance(im["id"], int) and im["width"] > 0 and im["height"] > 0, str(im))
        if check_headers:
            with Image.open(folder / im["file_name"]) as f:
                require(f.size == (im["width"], im["height"]), f"wrong image dimensions: {im}")
    require(len(anns) == len({a["id"] for a in anns}), f"{split}: duplicate annotation id")
    per_image = defaultdict(Counter)
    degenerate = []
    for a in anns:
        i, c = a["image_id"], a["category_id"]
        require(i in ids and c in range(10), f"bad reference in annotation {a['id']}")
        require(
            a.get("ignore", 0) == 0 and a.get("iscrowd", 0) in (0, 1),
            f"unsupported ignore/crowd encoding: {a['id']}",
        )
        x, y, w, h = a["bbox"]
        require(
            all(math.isfinite(z) for z in (x, y, w, h, a["area"]))
            and math.isclose(a["area"], w * h)
            and 0 <= x <= x + w <= ids[i]["width"]
            and 0 <= y <= y + h <= ids[i]["height"],
            f"unexpected bbox/area: {a['id']}",
        )
        if w == 0 or h == 0:
            degenerate.append(a["id"])
        elif not a.get("iscrowd", 0):
            per_image[i][c] += 1
    return data, per_image, degenerate, sha(path)


def stratify(image_ids, counts):
    # Each multilabel image enters exactly one stratum. Rarest = image frequency, not box count.
    ids = sorted(image_ids)
    frequency = Counter(c for i in ids for c in counts[i])
    groups = defaultdict(list)
    for i in ids:
        n = sum(counts[i].values())
        rare = min(counts[i], key=lambda c: (frequency[c], c)) if n else -1
        density = 0 if not n else 1 if n <= 20 else 2 if n <= 60 else 3
        groups[(rare, density)].append(i)
    total = len(ids)
    target = total // 2
    quota = {k: len(v) * target // total for k, v in groups.items()}
    ranking = sorted(groups, key=lambda k: (-(len(groups[k]) * target % total), k))
    for k in ranking[: target - sum(quota.values())]:
        quota[k] += 1
    rng = random.Random(SEED)
    selected, strata = [], []
    for key in sorted(groups):
        selected.extend(rng.sample(groups[key], quota[key]))
        strata.append(
            dict(
                rarest_class=key[0],
                density_bin=key[1],
                original=len(groups[key]),
                selected=quota[key],
            )
        )
    require(len(set(selected)) == target, "stratum quota mismatch")
    return sorted(selected), strata


def prepare(root, out, check_headers=False):
    train, counts, bad, train_sha = inspect_split(root, out, "train", check_headers)
    val, val_counts, val_bad, val_sha = inspect_split(root, out, "val", check_headers)
    train_files = {i["file_name"] for i in train["images"]}
    require(
        not train_files.intersection(i["file_name"] for i in val["images"]),
        "train/val filename overlap",
    )
    chosen, strata = stratify((im["id"] for im in train["images"]), counts)
    selected, invalid = set(chosen), set(bad)
    sub = dict(
        train,
        images=[im for im in train["images"] if im["id"] in selected],
        annotations=[
            a for a in train["annotations"] if a["image_id"] in selected and a["id"] not in invalid
        ],
    )

    def class_stats(ids, per_image, c):
        return dict(
            images=sum(c in per_image[i] for i in ids), boxes=sum(per_image[i][c] for i in ids)
        )

    all_ids = [im["id"] for im in train["images"]]
    val_ids = [im["id"] for im in val["images"]]
    stats = [
        dict(
            id=c,
            name=name,
            train=class_stats(all_ids, counts, c),
            subset=class_stats(chosen, counts, c),
            val=class_stats(val_ids, val_counts, c),
        )
        for c, name in enumerate(NAMES)
    ]
    require(all(s["subset"]["images"] for s in stats), "a class disappeared")
    dest = out / SUBSET
    if dest.exists():
        require(json.loads(dest.read_bytes()) == sub, "Existing subset differs")
    else:
        save_json(dest, sub)
    manifest = dict(
        seed=SEED,
        train_images=len(all_ids),
        subset_images=len(chosen),
        val_images=len(val_ids),
        train_annotations=len(train["annotations"]),
        subset_annotations=len(sub["annotations"]),
        val_annotations=len(val["annotations"]),
        ignored_degenerate_train_ids=bad,
        degenerate_ids_in_selection=sorted(
            invalid & {a["id"] for a in train["annotations"] if a["image_id"] in selected}
        ),
        degenerate_val_ids_preserved=val_bad,
        train_sha256=train_sha,
        val_sha256=val_sha,
        subset_sha256=sha(out / SUBSET),
        headers_checked=check_headers,
        classes=stats,
        strata=strata,
        selected_image_ids=chosen,
    )
    save_json(out / "subset_manifest.json", manifest, True)
    print(
        f"train {len(all_ids)} -> {len(chosen)}, {len(sub['annotations'])} boxes; full val {len(val_ids)}. {out}"
    )


def convert_split(root, split):
    """Reconstruct the paper's COCO detection export from VisDrone DET files."""
    from PIL import Image

    raw = root / f"VisDrone2019-DET-{split}"
    data = dict(
        images=[],
        annotations=[],
        categories=[
            {"id": i, "name": name, "supercategory": "none"} for i, name in enumerate(NAMES)
        ],
    )
    for image_id, image in enumerate(sorted((raw / "images").glob("*.jpg")), 1):
        with Image.open(image) as im:
            width, height = im.size
        data["images"].append(dict(id=image_id, file_name=image.name, width=width, height=height))
        ann = raw / "annotations" / (image.stem + ".txt")
        for line in ann.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            x, y, w, h, score, cat = map(int, line.split(",")[:6])
            if score <= 0 or not 1 <= cat <= 10:
                continue
            if min(x, y, w, h) < 0 or x + w > width or y + h > height:
                raise ValueError(f"Check bounding box in {ann.name}: {line}")
            # Preserve official ordering, including one degenerate row. The
            # training dataset filters empty boxes when loading full images.
            data["annotations"].append(
                dict(
                    id=len(data["annotations"]) + 1,
                    image_id=image_id,
                    category_id=cat - 1,
                    bbox=[x, y, w, h],
                    area=w * h,
                    iscrowd=0,
                )
            )
    expected = {"train": (6471, 343205), "val": (548, 38759)}[split]
    require(
        (len(data["images"]), len(data["annotations"])) == expected,
        f"Unexpected {split} split. Use VisDrone2019 DET.",
    )
    return data


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "dataset/visdrone")
    parser.add_argument(
        "--output-dir", type=Path, help="Default: annotations under the raw dataset root"
    )
    parser.add_argument(
        "--from-coco",
        action="store_true",
        help="Validate existing COCO files and generate only the subset",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.output_dir or root / "annotations"
    if not args.from_coco:
        for split in ("train", "val"):
            data = convert_split(root, split)
            path = out / f"instances_{split}.json"
            if path.exists():
                require(
                    json.loads(path.read_bytes()) == data,
                    f"Refusing to replace different annotations at {path}",
                )
            else:
                save_json(path, data)
            print(split, len(data["images"]), len(data["annotations"]), flush=True)
    prepare(root, out)


if __name__ == "__main__":
    main()
