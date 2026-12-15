"""Read-only, batch-1 FP32 eager inference benchmark of saved best EMA weights."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import copy
import gc
import hashlib
import json
import statistics
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from PIL import Image
import torch
import dgaf_deim
from engine.core import YAMLConfig
from calflops import calculate_flops

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs/benchmark"


def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "result.json").exists():
        raise FileExistsError("Archive runs/benchmark/result.json before rerunning.")
    if not torch.cuda.is_available():
        raise RuntimeError("The benchmark needs CUDA")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def save(data):
        (OUT / "result.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

    result = {
        "complete": False,
        "hardware": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "batch": 1,
        "shape": [1, 3, 1024, 1024],
        "precision": "FP32",
        "mode": "eager eval, no deploy fusion/compile/TensorRT; inference_mode; TF32 disabled; CPU threads=1",
        "timing_scope": "synchronized wall time, model plus GPU PostProcessor; excludes decode, resize, CPU-GPU transfer and saving",
        "warmup_per_round": 20,
        "samples_per_round": 50,
        "rounds": 3,
        "memory_scope": "peak PyTorch allocated/reserved; model plus one GPU input and forward/postprocess; excludes CUDA driver",
        "flops_scope": "calflops supported operations, model only, forward only; excludes grid_sample, topk and some elementwise operations; not total hardware operations",
        "runs": {},
        "script_sha256": sha(__file__),
    }
    data = json.loads(Path("dataset/visdrone/annotations/instances_val.json").read_text())
    images = [data["images"][i] for i in np.linspace(0, len(data["images"]) - 1, 8, dtype=int)]
    inputs = []
    for im in images:
        path = Path("dataset/visdrone/VisDrone2019-DET-val/images") / im["file_name"]
        with Image.open(path) as img:
            a = (
                np.array(
                    img.convert("RGB").resize((1024, 1024), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
                / 255.0
            )
        inputs.append(torch.from_numpy(a).permute(2, 0, 1).contiguous().unsqueeze(0))
    result["image_ids"] = [im["id"] for im in images]
    orders = [["A0", "Q", "HQ", "HQD"], ["HQD", "HQ", "Q", "A0"], ["Q", "HQD", "A0", "HQ"]]
    for rnd, order in enumerate(orders):
        for label in order:
            folder = ROOT / "runs/visdrone" / ("Q_first" if label == "Q" else label)
            checkpoint = folder / "best.pth"
            cfg = YAMLConfig(str(ROOT / "configs/visdrone" / f"{folder.name}.yml"))
            model = cfg.model.eval()
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
            assert ckpt["last_epoch"] + 1 == (
                json.loads((folder / "best_val_metrics.json").read_text(encoding="utf-8"))["epoch"]
                + 1
            )
            model.load_state_dict(ckpt["ema"]["module"], strict=True)
            del ckpt
            model.cuda()
            post = cfg.postprocessor.eval().cuda()
            x = inputs[0].cuda()
            sizes = torch.tensor([[images[0]["width"], images[0]["height"]]], device="cuda")
            with torch.inference_mode():
                for _ in range(20):
                    pred = post(model(x), sizes)
                del pred
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                times = []
                for i in range(50):
                    idx = i % len(inputs)
                    x.copy_(inputs[idx])
                    sizes.copy_(torch.tensor([[images[idx]["width"], images[idx]["height"]]]))
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    pred = post(model(x), sizes)
                    torch.cuda.synchronize()
                    times.append((time.perf_counter() - start) * 1000)
                    assert all(torch.isfinite(p["boxes"]).all() for p in pred)
                    del pred
                peak = torch.cuda.max_memory_allocated() / 2**20
                reserved = torch.cuda.max_memory_reserved() / 2**20
            if label not in result["runs"]:
                result["runs"][label] = {
                    "checkpoint_sha256": sha(checkpoint),
                    "checkpoint_epoch": (
                        json.loads((folder / "best_val_metrics.json").read_text(encoding="utf-8"))[
                            "epoch"
                        ]
                        + 1
                    ),
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "rounds": [],
                }
            r = result["runs"][label]
            r["rounds"].append(
                {
                    "index": rnd + 1,
                    "mean_ms": statistics.mean(times),
                    "median_ms": statistics.median(times),
                    "times_ms": times,
                    "peak_allocated_MiB": peak,
                    "peak_reserved_MiB": reserved,
                }
            )
            if rnd == 0:
                with torch.inference_mode():
                    flops, macs, params = calculate_flops(
                        copy.deepcopy(model),
                        args=[x],
                        print_results=False,
                        print_detailed=False,
                        output_as_string=False,
                    )
                r.update(counted_GFLOPs=float(flops) / 1e9, counted_GMACs=float(macs) / 1e9)
            all_times = [t for rr in r["rounds"] for t in rr["times_ms"]]
            r.update(
                mean_ms=statistics.mean(all_times),
                median_ms=statistics.median(all_times),
                p95_ms=float(np.percentile(all_times, 95)),
                fps=1000 / statistics.mean(all_times),
                peak_allocated_MiB=max(rr["peak_allocated_MiB"] for rr in r["rounds"]),
                peak_reserved_MiB=max(rr["peak_reserved_MiB"] for rr in r["rounds"]),
            )
            print(label, rnd + 1, r["mean_ms"], r["counted_GFLOPs"], flush=True)
            save(result)
            del model, post, x, sizes, cfg
            gc.collect()
            torch.cuda.empty_cache()
    result["complete"] = True
    save(result)
    print("BENCHMARK_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
