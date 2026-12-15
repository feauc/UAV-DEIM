"""Transfer compatible P4/P5 projections and attention weights to the three-scale TinyPerson model."""

import json
from pathlib import Path
import torch
from visdrone_run_support import write_json


class PyramidTransfer:
    def load_tuning_state(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        pretrained = state["ema"]["module"] if "ema" in state else state["model"]
        pretrained = dict(pretrained)
        current = self.model.state_dict()
        transfer_map = {}

        # The two-level COCO model indexes P4/P5 as 0/1; HR-P3 indexes them 1/2.
        # Move all projection entries together so batch-norm statistics follow the
        # same feature level as their convolution weights.
        for key in list(pretrained):
            parts = key.split(".")
            if len(parts) > 3 and parts[:2] == ["encoder", "input_proj"] and parts[2] in ("0", "1"):
                target_key = ".".join(parts[:2] + [str(int(parts[2]) + 1)] + parts[3:])
                transfer_map[key] = target_key
            elif key.startswith("encoder.downsample_convs.0."):
                transfer_map[key] = key.replace(
                    "encoder.downsample_convs.0.", "encoder.downsample_convs.1.", 1
                )
            elif key.startswith("encoder.pan_blocks.0."):
                transfer_map[key] = key.replace("encoder.pan_blocks.0.", "encoder.pan_blocks.1.", 1)
        shifted = {
            target_key: pretrained[source_key] for source_key, target_key in transfer_map.items()
        }
        for source_key in transfer_map:
            pretrained.pop(source_key)
        pretrained.update(shifted)

        # Copy the source deformable-attention sampling parameters for its P4/P5
        # levels to HR-P3's new levels 1/2. Leave the new P3 point rows at their
        # native initialization. The COCO model uses [6, 6] points; HR-P3 uses
        # [2, 6, 6].
        old_points = (6, 6)
        new_points = tuple(self.cfg.yaml_cfg["DFINETransformer"]["num_points"])
        heads = int(self.cfg.yaml_cfg["DFINETransformer"].get("nhead", 8))
        remapped_attention = []
        for key, target_tensor in current.items():
            if ".cross_attn." not in key or key not in pretrained:
                continue
            if key.endswith(("sampling_offsets.weight", "sampling_offsets.bias")):
                components = 2
            elif key.endswith(("attention_weights.weight", "attention_weights.bias")):
                components = 1
            else:
                continue
            source_tensor = pretrained[key]
            old_total, new_total = sum(old_points), sum(new_points)
            assert source_tensor.shape[0] == heads * old_total * components, (
                key,
                source_tensor.shape,
            )
            assert target_tensor.shape[0] == heads * new_total * components, (
                key,
                target_tensor.shape,
            )
            trailing = tuple(source_tensor.shape[1:])
            source_view = source_tensor.reshape(heads, old_total, components, *trailing)
            target_view = (
                target_tensor.detach()
                .cpu()
                .clone()
                .reshape(heads, new_total, components, *trailing)
            )
            for old_level, new_level in ((0, 1), (1, 2)):
                count_old, count_new = old_points[old_level], new_points[new_level]
                assert count_old == count_new
                old_start = sum(old_points[:old_level])
                new_start = sum(new_points[:new_level])
                target_view[:, new_start : new_start + count_new] = source_view[
                    :, old_start : old_start + count_old
                ]
            pretrained[key] = target_view.reshape_as(target_tensor)
            remapped_attention.append(key)

        # Validate every intended scale shift actually found a compatible tensor.
        for source_key, target_key in transfer_map.items():
            assert target_key in current, (source_key, target_key)
            assert current[target_key].shape == pretrained[target_key].shape, (
                source_key,
                target_key,
                current[target_key].shape,
                pretrained[target_key].shape,
            )
        assert len(remapped_attention) == 3 * 4, len(remapped_attention)

        pretrained = self._adjust_head_parameters(current, pretrained)
        matched, info = self._matched_state(current, pretrained)
        self.model.load_state_dict(matched, strict=False)
        transfer = {
            "source": str(path),
            "source_feature_levels": {"encoder.input_proj.0": "P4", "encoder.input_proj.1": "P5"},
            "target_feature_levels": {"encoder.input_proj.1": "P4", "encoder.input_proj.2": "P5"},
            "pan_downsample_mapping": "old index 0 (P4->P5) to new index 1 (P4->P5)",
            "attention_points_source": list(old_points),
            "attention_points_target": list(new_points),
            "attention_remapped_keys": remapped_attention,
            "shifted_keys": len(transfer_map),
            "shifted_module_counts": {
                "encoder.input_proj": sum(
                    key.startswith("encoder.input_proj.") for key in transfer_map
                ),
                "encoder.downsample_convs": sum(
                    key.startswith("encoder.downsample_convs.") for key in transfer_map
                ),
                "encoder.pan_blocks": sum(
                    key.startswith("encoder.pan_blocks.") for key in transfer_map
                ),
            },
            "loaded_tensors": len(matched),
            "target_tensors": len(current),
            "skipped_shape_mismatches": len(info["unmatched"]),
            "source_keys_without_target": len(info["missed"]),
        }
        output_dir = Path(self.cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / "pretrained_transfer.json", transfer)
        print("HRP3_PRETRAIN_TRANSFER", json.dumps(transfer), flush=True)
