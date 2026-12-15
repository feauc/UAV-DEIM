"""Render saved scientific data. Requires numpy, Pillow, matplotlib; no torch/GPU."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

GREEN = "#00e676"
RED = "#ff4b5c"
ORANGE = "#ffb300"
GRAY = "#bdbdbd"


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write(p, d):
    Path(p).write_text(
        json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


def overlap(box, gt, iod=False):
    b = np.asarray(box)
    g = np.asarray(gt)
    if not len(g):
        return np.zeros(0)
    lo = np.maximum(b[:2], g[:, :2])
    hi = np.minimum(b[2:], g[:, 2:])
    inter = np.maximum(hi - lo, 0).prod(1)
    area = np.maximum(b[2:] - b[:2], 0).prod()
    denom = area if iod else area + np.maximum(g[:, 2:] - g[:, :2], 0).prod(1) - inter
    return inter / np.maximum(denom, 1e-12)


def diagnose(pred, gt, score, iou):
    valid = [g for g in gt if not g["ignore"]]
    ignored = [g["box"] for g in gt if g["ignore"]]
    used = set()
    result = []
    order = np.argsort(-np.asarray(pred["scores"]), kind="stable")
    for i in order:
        if pred["scores"][i] < score:
            continue
        box = pred["boxes"][i]
        label = pred["labels"][i]
        choices = [j for j, g in enumerate(valid) if j not in used and g["label"] == label]
        values = overlap(box, [valid[j]["box"] for j in choices])
        match = None
        if len(values) and values.max() >= iou:
            match = choices[int(values.argmax())]
            used.add(match)
            state = "TP"
        elif len(ignored) and overlap(box, ignored, iod=True).max() >= iou:
            state = "IGN"
        else:
            state = "FP"
        result.append(
            {
                "box": box,
                "score": pred["scores"][i],
                "label": label,
                "state": state,
                "gt_id": valid[match]["id"] if match is not None else None,
            }
        )
    return result, [g for j, g in enumerate(valid) if j not in used]


def box(ax, b, color, style="-", label=None, lw=0.9):
    x1, y1, x2, y2 = b
    ax.add_patch(
        Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            fill=False,
            edgecolor=color,
            linewidth=lw,
            linestyle=style,
            clip_on=True,
        )
    )
    if label:
        ax.text(
            x1,
            y1,
            label,
            fontsize=5,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.65, "pad": 0.4, "edgecolor": "none"},
            clip_on=True,
        )


def base(ax, img, region):
    w, h = img.size
    ax.imshow(img, extent=(0, w, h, 0))
    ax.set_xlim(region[0], region[2])
    ax.set_ylim(region[3], region[1])
    ax.set_aspect("equal")
    ax.axis("off")


def prediction_panel(ax, img, sample, diag, label, region, show_labels):
    base(ax, img, region)
    if label == "GT":
        for g in sample["gt"]:
            box(ax, g["box"], GRAY if g["ignore"] else GREEN, ":" if g["ignore"] else "-")
        return
    detections, missed = diag[label]
    for g in sample["gt"]:
        if g["ignore"]:
            box(ax, g["box"], GRAY, ":", lw=0.5)
    for g in missed:
        box(ax, g["box"], ORANGE, "--", lw=0.8)
    for p in detections:
        txt = (
            f"{sample['categories'].get(str(p['label']),p['label'])} {p['score']:.2f}"
            if show_labels
            else None
        )
        box(ax, p["box"], {"TP": GREEN, "FP": RED, "IGN": GRAY}[p["state"]], label=txt)


def save(fig, path, dpi):
    fig.savefig(path.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig2(m, out, dpi):
    all_diags = []
    labels = ["GT"] + m["models_order"]
    n = len(labels)
    legend = [
        Line2D([0], [0], color=c, lw=2, linestyle=ls, label=t)
        for c, ls, t in [
            (GREEN, "-", "Matched prediction / valid GT"),
            (RED, "-", "Unmatched prediction"),
            (ORANGE, "--", "Missed valid GT"),
            (GRAY, ":", "Ignored region/detection"),
        ]
    ]
    for s in m["samples"]:
        img = Image.open(s["file"]).convert("RGB")
        diag = {}
        for label in m["models_order"]:
            diag[label] = diagnose(
                read(out / s["predictions"][label]), s["gt"], m["score_threshold"], m["match_iou"]
            )
        all_diags.append(diag)
        fig, axes = plt.subplots(2, n, figsize=(4 * n, 7), squeeze=False)
        for row, region in enumerate([[0, 0, s["width"], s["height"]], s["roi"]]):
            for col, label in enumerate(labels):
                ax = axes[row, col]
                prediction_panel(ax, img, s, diag, label, region, m["show_labels"])
                ax.set_title(
                    label + (" | full image" if row == 0 else " | same detail region"), fontsize=11
                )
                if row == 0:
                    box(ax, s["roi"], "#00bfff", "--", lw=1.5)
        fig.suptitle(
            f"{m['dataset']} validation image {s['image_id']} | score >= {m['score_threshold']:.2f}, diagnostic IoU >= {m['match_iou']:.2f}",
            fontsize=13,
        )
        fig.legend(handles=legend, loc="lower center", ncol=2, fontsize=10)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.12, hspace=0.15, wspace=0.03)
        save(fig, out / f"fig2_{s['image_id']}", dpi)
        write(
            out / f"fig2_{s['image_id']}_diagnostics.json",
            {
                k: {
                    "detections": v[0],
                    "missed_gt": v[1],
                    "whole_image_counts": {
                        "TP": sum(x["state"] == "TP" for x in v[0]),
                        "FP": sum(x["state"] == "FP" for x in v[0]),
                        "FN": len(v[1]),
                        "IGN": sum(x["state"] == "IGN" for x in v[0]),
                    },
                }
                for k, v in diag.items()
            },
        )
    # Compact ROI-only multipanel for the paper; all chosen cases retained.
    fig, axes = plt.subplots(
        len(m["samples"]), n, figsize=(4 * n, 3.2 * len(m["samples"]) + 0.8), squeeze=False
    )
    for row, (s, diag) in enumerate(zip(m["samples"], all_diags)):
        img = Image.open(s["file"]).convert("RGB")
        for col, label in enumerate(labels):
            prediction_panel(axes[row, col], img, s, diag, label, s["roi"], m["show_labels"])
            axes[row, col].set_title(f"{label} | ID {s['image_id']}", fontsize=10)
    fig.legend(handles=legend, loc="lower center", ncol=2, fontsize=9)
    fig.suptitle(
        f"{m['dataset']} | identical display threshold {m['score_threshold']:.2f}; fixed original-coordinate detail regions",
        fontsize=12,
    )
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.10, top=0.91, hspace=0.30, wspace=0.07)
    save(fig, out / "fig2_selected_details", dpi)


def fig3(m, out, dpi):
    for s in m["samples"]:
        img = Image.open(s["file"]).convert("RGB")
        maps = dict(np.load(out / s["maps"]))
        h, w = maps["dx"].shape
        W, H = s["width"], s["height"]
        roi = s["roi"]
        shared = float(
            np.percentile(
                np.concatenate(
                    [maps[k].ravel() for k in ["up_rms", "alignment_rms", "residual_rms"]]
                ),
                99,
            )
        )
        shared = max(shared, 1e-12)
        scale_info = {
            "shared_feature_RMS_vmin": 0,
            "shared_feature_RMS_vmax_joint_P99": shared,
            "clipped_fraction": {
                k: float(np.mean(maps[k] > shared))
                for k in ["up_rms", "alignment_rms", "residual_rms"]
            },
            "offset_magnitude_vmax": float(np.sqrt(2) * s["max_offset_per_axis"]),
            "gate_range": [0, 1],
        }
        write(out / f"{s['image_id']}_{s['branch']}_scales.json", scale_info)
        for detail in (False, True):
            region = roi if detail else [0, 0, W, H]
            fig, axes = plt.subplots(2, 3, figsize=(14, 9.6))
            ax = axes[0, 0]
            base(ax, img, region)
            for g in s["gt"]:
                box(ax, g["box"], GRAY if g["ignore"] else GREEN, lw=0.55)
            if not detail:
                box(ax, roi, "#00bfff", "--", lw=1.4)
            ax.set_title("(a) Image and ground truth", fontsize=11)
            specs = [
                ("up_rms", "(b) Nearest upsample U: channel RMS", shared, "magma", "Feature RMS"),
                (
                    "offset_magnitude",
                    "(c) Sampling offset magnitude",
                    np.sqrt(2) * s["max_offset_per_axis"],
                    "viridis",
                    "Destination-feature pixels",
                ),
                ("gate", "(d) Alignment gate", 1.0, "viridis", "Sigmoid gate"),
                (
                    "alignment_rms",
                    "(e) Gated difference g(A-U): RMS",
                    shared,
                    "magma",
                    "Feature RMS",
                ),
                ("residual_rms", "(f) Independent residual R: RMS", shared, "magma", "Feature RMS"),
            ]
            for ax, (key, title, vmax, cmap, unit) in zip(axes.ravel()[1:], specs):
                base(ax, img, region)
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
                ax.set_xlim(region[0], region[2])
                ax.set_ylim(region[3], region[1])
                ax.set_title(title, fontsize=11)
                fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02, label=unit)
                if key == "offset_magnitude":
                    step = max(
                        1,
                        int(
                            min((region[2] - region[0]) * w / W, (region[3] - region[1]) * h / H)
                            / 14
                        ),
                    )
                    yy, xx = np.mgrid[0:h:step, 0:w:step]
                    xx0 = (xx + 0.5) * W / w
                    yy0 = (yy + 0.5) * H / h
                    keep = (
                        (xx0 >= region[0])
                        & (xx0 < region[2])
                        & (yy0 >= region[1])
                        & (yy0 < region[3])
                    )
                    gain = m["arrow_gain"]
                    ax.quiver(
                        xx0[keep],
                        yy0[keep],
                        maps["dx"][::step, ::step][keep] * W / w * gain,
                        maps["dy"][::step, ::step][keep] * H / h * gain,
                        color="white",
                        angles="xy",
                        scale_units="xy",
                        scale=1,
                        width=0.004,
                    )
                    ax.set_title(title + f"\nArrows x{gain:g} (display only)", fontsize=10)
            fig.suptitle(
                f"HQD | VisDrone ID {s['image_id']} | {s['branch']} | {'detail region' if detail else 'full image'}",
                fontsize=14,
            )
            fig.text(
                0.5,
                0.015,
                "U is inside HQD, not A0. Arrows indicate sampling direction. Linear color scales; feature RMS shares one scale (joint P99 clipping).",
                ha="center",
                fontsize=9,
            )
            fig.subplots_adjust(
                left=0.025, right=0.985, bottom=0.09, top=0.88, hspace=0.40, wspace=0.22
            )
            save(
                fig,
                out / f"fig3_{s['image_id']}_{s['branch']}_{'detail' if detail else 'full'}",
                dpi,
            )


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--dpi", type=int, default=180)
    args = p.parse_args()
    m = read(args.manifest)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.titlesize": 11})
    {"fig2": fig2, "fig3": fig3}[m["figure"]](m, args.manifest.parent, args.dpi)
    print(f"RENDER_COMPLETE {args.manifest.parent}", flush=True)


if __name__ == "__main__":
    main()
