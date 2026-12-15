"""Re-render saved predictions/features; never imports torch or changes experiments."""

from pathlib import Path
import sys, json, hashlib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

BASE = Path(__file__).resolve().parent
ROOT = BASE
sys.path.insert(0, str(ROOT))
from paper_visualization.render import (
    read,
    diagnose,
    prediction_panel,
    base,
    box,
    save,
    GREEN,
    GRAY,
)

OUT = BASE / "paper_figures" / "panels"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 11})
sources = {}
diagnostics = {}


def track(p):
    p = Path(p)
    sources[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def load(p):
    return read(track(p))


def detection(folder, name, threshold, full=False):
    folder = ROOT / "paper_figures" / folder
    m = load(folder / "manifest.json")
    labels = ["GT"] + m["models_order"]
    rows = 2 if full else len(m["samples"])
    fig, axes = plt.subplots(rows, 4, figsize=(15.2, 3.1 * rows), squeeze=False)
    counts = []
    for si, s in enumerate(m["samples"]):
        if full:
            original = list(s["roi"])
            a, b, c, d = original
            rw, rh = 256, 192
            centers = np.array(
                [
                    [(g["box"][0] + g["box"][2]) / 2, (g["box"][1] + g["box"][3]) / 2]
                    for g in s["gt"]
                    if not g["ignore"]
                ]
            )
            candidates = []
            for x, y in centers:
                if a <= x < c and b <= y < d:
                    left = float(np.clip(x - rw / 2, a, c - rw))
                    top = float(np.clip(y - rh / 2, b, d - rh))
                    count = int(
                        (
                            (centers[:, 0] >= left)
                            & (centers[:, 0] < left + rw)
                            & (centers[:, 1] >= top)
                            & (centers[:, 1] < top + rh)
                        ).sum()
                    )
                    candidates.append((-count, left, top))
            _, left, top = min(candidates)
            s["roi"] = [left, top, left + rw, top + rh]
        img = Image.open(track(s["file"])).convert("RGB")
        diag = {
            k: diagnose(load(folder / s["predictions"][k]), s["gt"], threshold, m["match_iou"])
            for k in m["models_order"]
        }
        for row in range(2) if full else [si]:
            region = [0, 0, s["width"], s["height"]] if full and row == 0 else s["roi"]
            for col, label in enumerate(labels):
                ax = axes[row, col]
                prediction_panel(ax, img, s, diag, label, region, False)
                ax.set_title(
                    label
                    + (
                        f" · ID {s['image_id']}"
                        if not full
                        else (" · full" if row == 0 else " · detail")
                    ),
                    fontsize=14,
                    pad=8,
                )
                if full and row == 0:
                    box(ax, s["roi"], "#00bfff", "--", lw=1.2)
        counts.append(
            {
                "image_id": s["image_id"],
                "roi": s["roi"],
                "score": threshold,
                "whole": {
                    k: {
                        "TP": sum(d["state"] == "TP" for d in ds),
                        "FP": sum(d["state"] == "FP" for d in ds),
                        "IGN": sum(d["state"] == "IGN" for d in ds),
                        "FN": len(missed),
                    }
                    for k, (ds, missed) in diag.items()
                },
            }
        )
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=0.95, hspace=0.17, wspace=0.04)
    save(fig, OUT / name, 260)
    diagnostics[name] = counts


def heat(folder):
    folder = ROOT / "paper_figures" / folder
    m = load(folder / "manifest.json")
    s = next(s for s in m["samples"] if s["image_id"] == 375)
    maps = dict(np.load(track(folder / s["maps"])))
    img = Image.open(track(s["file"])).convert("RGB")
    h, w = maps["dx"].shape
    W, H = s["width"], s["height"]
    roi = s["roi"]
    shared = float(
        np.percentile(
            np.concatenate([maps[k].ravel() for k in ["up_rms", "alignment_rms", "residual_rms"]]),
            99,
        )
    )
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.5))
    base(axes[0, 0], img, roi)
    for g in s["gt"]:
        box(axes[0, 0], g["box"], GRAY if g["ignore"] else GREEN, lw=0.55)
    axes[0, 0].set_title("(a) Image and ground truth", fontsize=14, pad=14)
    specs = [
        ("up_rms", "(b) Upsampled feature U", shared, "magma", "Channel RMS"),
        (
            "offset_magnitude",
            "(c) Sampling offsets",
            np.sqrt(2) * s["max_offset_per_axis"],
            "viridis",
            "Feature pixels",
        ),
        ("gate", "(d) Alignment gate g", 1.0, "viridis", "Gate"),
        ("alignment_rms", "(e) Gated difference g(A − U)", shared, "magma", "Channel RMS"),
        ("residual_rms", "(f) Residual R", shared, "magma", "Channel RMS"),
    ]
    for ax, (key, title, vmax, cmap, unit) in zip(axes.ravel()[1:], specs):
        base(ax, img, roi)
        im = ax.imshow(
            maps[key],
            extent=(0, W, H, 0),
            origin="upper",
            cmap=cmap,
            vmin=0,
            vmax=vmax,
            alpha=0.85,
            interpolation="nearest",
        )
        ax.set_xlim(roi[0], roi[2])
        ax.set_ylim(roi[3], roi[1])
        ax.set_title(title, fontsize=14, pad=9)
        cb = fig.colorbar(im, ax=ax, shrink=0.72, pad=0.025)
        cb.set_label(unit, fontsize=11)
        if key == "offset_magnitude":
            step = 4
            yy, xx = np.mgrid[0:h:step, 0:w:step]
            xx0 = (xx + 0.5) * W / w
            yy0 = (yy + 0.5) * H / h
            keep = (xx0 >= roi[0]) & (xx0 < roi[2]) & (yy0 >= roi[1]) & (yy0 < roi[3])
            ax.quiver(
                xx0[keep],
                yy0[keep],
                maps["dx"][::step, ::step][keep] * W / w * 6,
                maps["dy"][::step, ::step][keep] * H / h * 6,
                color="white",
                angles="xy",
                scale_units="xy",
                scale=1,
                width=0.005,
            )
    fig.subplots_adjust(left=0.01, right=0.985, bottom=0.01, top=0.94, hspace=0.25, wspace=0.26)
    save(fig, OUT / "fig5_dgaf_shared", 260)
    vmax = float(np.percentile(maps["alignment_rms"], 99))
    fig, ax = plt.subplots(figsize=(7, 4.8))
    base(ax, img, roi)
    im = ax.imshow(
        maps["alignment_rms"],
        extent=(0, W, H, 0),
        origin="upper",
        cmap="magma",
        vmin=0,
        vmax=vmax,
        alpha=0.85,
        interpolation="nearest",
    )
    ax.set_xlim(roi[0], roi[2])
    ax.set_ylim(roi[3], roi[1])
    fig.colorbar(im, ax=ax, shrink=0.85, label="Channel RMS · independent scale")
    save(fig, OUT / "figS3_alignment_independent", 260)
    yy, xx = np.mgrid[0:h, 0:w]
    mask = (
        ((xx + 0.5) * W / w >= roi[0])
        & ((xx + 0.5) * W / w < roi[2])
        & ((yy + 0.5) * H / h >= roi[1])
        & ((yy + 0.5) * H / h < roi[3])
    )
    diagnostics["heatmap"] = {
        "shared_vmax": shared,
        "independent_vmax": vmax,
        "arrow_step": 4,
        "arrow_gain": 6,
        "roi_rms": {
            k: float(np.sqrt(np.mean(maps[k][mask] ** 2)))
            for k in ["up_rms", "alignment_rms", "residual_rms"]
        },
    }


def curves():

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    for k in ("A0", "Q", "HQ", "HQD"):
        path = track(ROOT / "runs" / "visdrone" / k / "log.txt")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        v = {
            "curve": [
                dict(
                    epoch=r["epoch"] + 1,
                    AP=r["test_coco_eval_bbox"][0] * 100,
                    APs=r["test_coco_eval_bbox"][3] * 100,
                )
                for r in rows
            ]
        }
        for ax, metric in zip(axes, ["AP", "APs"]):
            ax.plot(
                [r["epoch"] for r in v["curve"]], [r[metric] for r in v["curve"]], label=k, lw=1.4
            )
    for ax, metric in zip(axes, ["AP", "APs"]):
        ax.set(xlabel="Epoch", ylabel=metric + " (%)", xlim=(1, 56))
        ax.axvline(27, color=".55", ls=":", lw=1)
        ax.grid(alpha=0.18)
        ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    save(fig, OUT / "figS1_training_curves", 260)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vis", type=Path, help="Detection directory for IDs 375 6 390")
    parser.add_argument("--tiny", type=Path, help="Detection directory for ID 566")
    parser.add_argument("--features", type=Path, help="Feature directory for P4P3 ID 375")
    parser.add_argument("--curves", action="store_true")
    args = parser.parse_args()
    if not any(vars(args).values()):
        parser.error("Choose at least one panel")
    if args.vis:
        detection(args.vis.resolve(), "fig3_visdrone", 0.3)
    if args.tiny:
        detection(args.tiny.resolve(), "fig4_tinyperson_020", 0.2, True)
        detection(args.tiny.resolve(), "figS2_tinyperson_030", 0.3, True)
    if args.features:
        heat(args.features.resolve())
    if args.curves:
        curves()
    (OUT / "figure_evidence.json").write_text(
        json.dumps({"sources": sources, "diagnostics": diagnostics}, ensure_ascii=False, indent=2),
        encoding="utf8",
    )
    print("FIGURES_COMPLETE", OUT)
