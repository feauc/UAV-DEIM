"""Extract the TinyPerson mirror without re-encoding its images."""

import argparse
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path, PurePosixPath
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=str(ROOT / "dataset/tinyperson/downloads"))
    args = parser.parse_args()
    out = ROOT / "dataset/tinyperson/parquet_raw"
    assert not (
        out / "import_audit.json"
    ).exists(), "Already imported; verify existing audit instead of overwriting"
    audit = {
        "source": "user-provided shijli/tinyperson Parquet mirror",
        "official_archive_byte_equivalence_verified": False,
        "image_bytes_reencoded": False,
        "bbox_precision": "float32 stored in Parquet; original JSON precision cannot be recovered",
        "reconstructed_fields": ["annotation id", "area=bbox_width*bbox_height", "iscrowd=0"],
        "not_available": ["original segmentation polygons", "original annotation ids"],
        "splits": {},
    }
    all_ids = set()
    for split, size, rows_expected, boxes_expected in [
        ("train", 183053823, 794, 42197),
        ("test", 279301867, 816, 30454),
    ]:
        src = Path(args.input_dir) / f"{split}-00000-of-00001.parquet"
        assert src.stat().st_size == size
        parquet = pq.ParquetFile(src)
        assert parquet.metadata.num_rows == rows_expected
        metadata = json.loads(parquet.schema_arrow.metadata[b"huggingface"])
        categories = metadata["info"]["features"]["objects"]["category"]["feature"]["names"]
        assert categories == ["sea_person", "earth_person"], categories
        data = {
            "info": {"description": "Reconstructed from TinyPerson Parquet; see import_audit.json"},
            "images": [],
            "annotations": [],
            "categories": [
                {"id": i + 1, "name": name, "supercategory": "person"}
                for i, name in enumerate(categories)
            ],
        }
        image_audit = {}
        counts = Counter()
        dense_ids = set()
        outside = []
        for batch in parquet.iter_batches(batch_size=8):
            for row in batch.to_pylist():
                name = PurePosixPath(row["file_name"])
                assert (
                    not name.is_absolute()
                    and ".." not in name.parts
                    and "\\" not in str(name)
                    and ":" not in str(name)
                )
                iid = row["image_id"]
                assert iid not in all_ids
                all_ids.add(iid)
                blob = row["image"]["bytes"]
                assert blob
                with Image.open(io.BytesIO(blob)) as image:
                    assert image.size == (row["width"], row["height"])
                    pixels = image.convert("RGB").tobytes()
                path = out / split / Path(str(name))
                path.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256(blob).hexdigest()
                if path.exists():
                    assert sha(path) == digest
                else:
                    path.write_bytes(blob)
                data["images"].append(
                    dict(id=iid, file_name=str(name), width=row["width"], height=row["height"])
                )
                objects = row["objects"]
                n = len(objects["bbox"])
                assert set(objects) == {
                    "bbox",
                    "category",
                    "ignore",
                    "uncertain",
                    "logo",
                    "in_dense_image",
                }
                assert all(len(v) == n for v in objects.values())
                is_dense = "labeled_dense_images" in name.parts or any(objects["in_dense_image"])
                if is_dense:
                    dense_ids.add(iid)
                image_audit[str(iid)] = {
                    "file_name": f"{split}/{name}",
                    "sha256": digest,
                    "pixel_sha256": hashlib.sha256(pixels).hexdigest(),
                    "size": [row["width"], row["height"]],
                    "dense": is_dense,
                    "boxes": n,
                }
                for j in range(n):
                    cat = objects["category"][j]
                    assert cat in (0, 1)
                    x, y, w, h = objects["bbox"][j]
                    assert all(math.isfinite(v) for v in [x, y, w, h]) and w > 0 and h > 0
                    a = dict(
                        id=len(data["annotations"]) + 1,
                        image_id=iid,
                        category_id=cat + 1,
                        bbox=[x, y, w, h],
                        area=w * h,
                        iscrowd=0,
                    )
                    for key in ["ignore", "uncertain", "logo", "in_dense_image"]:
                        a[key] = bool(objects[key][j])
                        counts[key] += a[key]
                    if min(x, y) < 0 or x + w > row["width"] + 1e-3 or y + h > row["height"] + 1e-3:
                        outside.append(a["id"])
                    data["annotations"].append(a)
                if len(data["images"]) % 100 == 0:
                    print(split, "validated images", len(data["images"]), flush=True)
        assert len(data["images"]) == rows_expected and len(data["annotations"]) == boxes_expected
        write(out / "annotations" / f"tiny_set_{split}_with_dense.json", data)
        nd = dict(
            data,
            images=[im for im in data["images"] if im["id"] not in dense_ids],
            annotations=[a for a in data["annotations"] if a["image_id"] not in dense_ids],
        )
        assert len(nd["images"]) == {"train": 746, "test": 786}[split]
        write(out / "annotations" / f"tiny_set_{split}.json", nd)
        audit["splits"][split] = {
            "parquet_path": str(src.resolve()),
            "bytes": size,
            "sha256": sha(src),
            "images": len(data["images"]),
            "annotations": len(data["annotations"]),
            "non_dense_images": len(nd["images"]),
            "dense_images": len(dense_ids),
            "flag_counts": dict(counts),
            "out_of_bounds_annotation_ids": outside,
            "image_audit": image_audit,
        }
        print("IMPORTED", split, len(nd["images"]), "non-dense images", flush=True)
    write(out / "import_audit.json", audit)
    print("IMPORT_COMPLETE", out, flush=True)


if __name__ == "__main__":
    main()
