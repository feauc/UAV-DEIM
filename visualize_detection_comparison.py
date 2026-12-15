"""Figures 3 and 4: actual A0/HQ/HQD predictions with matched validation preprocessing."""

from paper_visualization.common import *


def main():
    p = parser(__doc__)
    p.add_argument(
        "--models", nargs="+", choices=["A0", "Q", "HQ", "HQD"], default=["A0", "HQ", "HQD"]
    )
    p.add_argument("--score-threshold", type=float, default=0.3)
    p.add_argument(
        "--match-iou",
        type=float,
        default=0.5,
        help="Diagnostic greedy matching, not official evaluation",
    )
    p.add_argument("--show-labels", action="store_true")
    args = p.parse_args()
    if not 0 <= args.score_threshold <= 1 or not 0 < args.match_iou <= 1:
        p.error("Invalid threshold")
    if len(args.models) != len(set(args.models)):
        p.error("Duplicate model names")
    task = setup(args, "fig2")
    if task is None:
        return
    data, ids, out, m = task
    m.update(
        models_order=args.models,
        score_threshold=args.score_threshold,
        match_iou=args.match_iou,
        show_labels=args.show_labels,
        display_rule="Same confidence threshold for all models, all surviving postprocessor boxes; no additional VisDrone NMS. Tiny uses native tile merge/NMS 0.5/max200 before display threshold.",
        matching_rule="Score-ordered, class-aware greedy IoU matching to valid GT; unmatched detections overlapping ignored regions by IoD>=match_iou are gray. Diagnostic only, NOT COCO/Tiny evaluator/AP.",
        legend={
            "green": "matched prediction",
            "red": "unmatched prediction",
            "orange dashed": "unmatched valid GT",
            "gray": "ignored GT/prediction",
        },
    )
    for iid in ids:
        im = data.images[iid]
        m["samples"].append(
            {
                "image_id": iid,
                "file": str(data.image_path(iid)),
                "image_sha256": sha(data.image_path(iid)),
                "width": im["width"],
                "height": im["height"],
                "roi": data.roi(iid, args.roi),
                "gt": data.gt(iid),
                "categories": data.categories,
                "predictions": {},
            }
        )
    for label in args.models:
        model, post, info = load_model(args.dataset, label, args.device)
        m["models"][label] = info
        for sample in m["samples"]:
            iid = sample["image_id"]
            pred = data.predict(model, post, iid, args.device)
            assert torch.isfinite(pred["boxes"]).all() and torch.isfinite(pred["scores"]).all()
            assert set(pred["labels"].tolist()) <= set(data.categories)
            file = f"{label}_{iid}_predictions.json"
            write(out / file, {k: v.tolist() for k, v in pred.items()})
            sample["predictions"][label] = file
            print(f'FIG2 {label} image={iid} predictions={len(pred["scores"])}', flush=True)
        del model, post
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finish(args, out, m)


if __name__ == "__main__":
    main()
