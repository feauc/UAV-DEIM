"""Figure 5: capture real DGAF activations, without replacing its forward method."""

from paper_visualization.common import *
from torch.nn import functional as F
from modules.dgaf import DGAF


class DGAFCapture:
    def __init__(self, model):
        self.handles = []
        self.values = {}
        for name, module in model.named_modules():
            if not isinstance(module, DGAF):
                continue
            assert module.enabled
            self.values[name] = {"max_offset": module.max_offset}

            def save(key, field, value):
                self.values[key][field] = value.detach().float().cpu().clone()

            self.handles.append(
                module.register_forward_pre_hook(
                    lambda mod, ins, key=name: save(
                        key, "up", F.interpolate(ins[0], size=ins[1].shape[-2:], mode="nearest")
                    )
                )
            )
            self.handles.append(
                module.offset.register_forward_hook(
                    lambda mod, ins, out, key=name: save(key, "offset_raw", out)
                )
            )
            self.handles.append(
                module.gate.register_forward_hook(
                    lambda mod, ins, out, key=name: save(key, "gate_raw", out)
                )
            )
            self.handles.append(
                module.refine.register_forward_pre_hook(
                    lambda mod, ins, key=name, c=module.channels: save(
                        key, "aligned", ins[0][:, :c]
                    )
                )
            )
            self.handles.append(
                module.refine.register_forward_hook(
                    lambda mod, ins, out, key=name: save(key, "residual", out)
                )
            )
            self.handles.append(
                module.register_forward_hook(
                    lambda mod, ins, out, key=name: save(key, "output", out)
                )
            )
        if not self.values:
            raise ValueError("Model contains no enabled DGAF")

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def maps(self):
        result = {}
        for name, v in self.values.items():
            u, a, r, y = [v[k] for k in ["up", "aligned", "residual", "output"]]
            offset = v["max_offset"] * v["offset_raw"].tanh()
            gate = v["gate_raw"].sigmoid()
            align = gate * (a - u)
            expected = u + align + r
            error = (expected - y).abs().max().item()
            torch.testing.assert_close(y, expected, rtol=2e-5, atol=2e-5)

            def rms(t):
                return t[0].square().mean(0).sqrt().numpy()

            maps = {
                "dx": offset[0, 0].numpy(),
                "dy": offset[0, 1].numpy(),
                "offset_magnitude": offset[0].square().sum(0).sqrt().numpy(),
                "gate": gate[0, 0].numpy(),
                "up_rms": rms(u),
                "aligned_rms": rms(a),
                "alignment_rms": rms(align),
                "residual_rms": rms(r),
                "total_change_rms": rms(y - u),
            }
            assert all(np.isfinite(x).all() for x in maps.values())
            result[name] = (
                maps,
                {
                    "reconstruction_max_abs_error": error,
                    "max_offset_per_axis": v["max_offset"],
                    "feature_shape": list(u.shape),
                    "residual_rms_mean": float(maps["residual_rms"].mean()),
                },
            )
        return result


def main():
    p = parser(__doc__)
    p.set_defaults(dataset="visdrone")
    p.add_argument("--branches", nargs="+", choices=["P4P3", "P5P4"], default=["P4P3"])
    p.add_argument(
        "--arrow-gain",
        type=float,
        default=6.0,
        help="Display magnification only, printed on figure",
    )
    args = p.parse_args()
    if args.dataset != "visdrone":
        p.error(
            "The response maps use whole-image VisDrone. Tiny tile fields cannot be overlaid as a whole-image field."
        )
    if args.arrow_gain <= 0:
        p.error("arrow-gain must be positive")
    task = setup(args, "fig3")
    if task is None:
        return
    data, ids, out, m = task
    model, post, info = load_model("visdrone", "HQD", args.device)
    m["models"]["HQD"] = info
    m.update(
        arrow_gain=args.arrow_gain,
        map_definition="Channel RMS = sqrt(mean_c(feature^2)); offsets are destination-feature pixels; arrows show sampling direction, not object motion. Shared linear 0..joint P99 scale for U/alignment/residual; gate fixed 0..1; offset fixed 0..sqrt(2)*max_offset. Full unnormalized maps saved in NPZ.",
        interpretation="U is the nearest-upsampled input INSIDE HQD, not features extracted from A0. No causal or attention claim.",
    )
    branches = {"encoder.dgaf.0": "P5P4", "encoder.dgaf.1": "P4P3"}
    for iid in ids:
        x, target = data.loader_dataset[data.index[iid]]
        x = x.unsqueeze(0).to(args.device)
        with torch.inference_mode():
            reference = model(x)
            capture = DGAFCapture(model)
            try:
                hooked = model(x)
                for k in ["pred_logits", "pred_boxes"]:
                    torch.testing.assert_close(reference[k], hooked[k], rtol=0, atol=0)
                values = capture.maps()
            finally:
                capture.remove()
        im = data.images[iid]
        for name, (maps, stats) in values.items():
            if name not in branches:
                raise ValueError(f"Unexpected DGAF location: {name}")
            branch = branches[name]
            if branch not in args.branches:
                continue
            filename = f"{iid}_{branch}_maps.npz"
            np.savez_compressed(out / filename, **maps)
            m["samples"].append(
                {
                    "image_id": iid,
                    "file": str(data.image_path(iid)),
                    "image_sha256": sha(data.image_path(iid)),
                    "width": im["width"],
                    "height": im["height"],
                    "roi": data.roi(iid, args.roi),
                    "gt": data.gt(iid),
                    "branch": branch,
                    "module": name,
                    "maps": filename,
                    "hook_output_unchanged": True,
                    **stats,
                }
            )
            print(
                f'FIG3 image={iid} {branch} reconstruction_error={stats["reconstruction_max_abs_error"]:.3g}',
                flush=True,
            )
        del reference, hooked, capture, values, x
    finish(args, out, m)


if __name__ == "__main__":
    main()
