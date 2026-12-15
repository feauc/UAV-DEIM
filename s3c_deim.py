"""Opt-in S3C integration; historical DEIM / D-FINE source files stay unchanged.

Import this module before YAMLConfig constructs a ``model: S3CDEIM`` model.
The injected backbone, encoder and DFINETransformer retain their original
parameter paths. Only ``decoder.decoder.layers.<i>.cross_attn.s3c.*`` is new.

Sampling geometry and aggregation follow the local D-FINE implementation
(engine/deim/dfine_decoder.py and engine/deim/utils.py), copyright 2024 the
DEIM / D-FINE authors. S3C reuses each sampled value; no second grid_sample is
introduced to obtain the scale evidence.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from engine.core import register
from engine.deim.deim import DEIM
from engine.deim.dfine_decoder import MSDeformableAttention
from modules.s3c import SampledScaleCalibration


class S3CMSDeformableAttention(MSDeformableAttention):
    """Original attention with an optional calibration after reading samples."""

    def __init__(self, original, hidden_dim=32, max_bias=0.5):
        if not isinstance(original, MSDeformableAttention):
            raise TypeError("S3C requires the local MSDeformableAttention module")
        if isinstance(original, S3CMSDeformableAttention):
            raise ValueError("S3C attention must not be installed twice")
        if original.method != "default":
            raise ValueError("S3C currently supports bilinear default attention only")
        points = list(original.num_points_list)
        if len(points) != original.num_levels or any(
            not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in points
        ):
            raise ValueError("S3C requires one positive sampling-point count per level")

        # All new random parameters are constructed on CPU. Restoring its RNG
        # preserves the inherited baseline initialization and data RNG stream.
        with torch.random.fork_rng(devices=[]):
            super().__init__(
                embed_dim=original.embed_dim,
                num_heads=original.num_heads,
                num_levels=original.num_levels,
                num_points=points,
                method=original.method,
                offset_scale=original.offset_scale,
            )
            # Load while the state dict still has exactly the original schema.
            self.load_state_dict(original.state_dict(), strict=True)
            self.s3c = SampledScaleCalibration(self.head_dim, hidden_dim, max_bias)
        self.s3c_enabled = True
        reference = original.sampling_offsets.weight
        self.to(device=reference.device, dtype=reference.dtype)
        for name, parameter in original.named_parameters():
            self.get_parameter(name).requires_grad_(parameter.requires_grad)
        self.train(original.training)

    def forward(self, query, reference_points, value, value_spatial_shapes):
        # An explicit diagnostic bypass, and max_bias=0, both execute the native
        # implementation exactly. Enabling zero-initialized S3C still executes
        # its branch, allowing the final MLP layer to receive a first gradient.
        if not self.s3c_enabled or self.s3c.max_bias == 0:
            return super().forward(query, reference_points, value, value_spatial_shapes)
        if reference_points.ndim != 4 or reference_points.shape[2:] != (1, 4):
            raise ValueError("S3C expects shared cxcywh references shaped [B, Q, 1, 4]")
        if len(value_spatial_shapes) != self.num_levels or len(value) != self.num_levels:
            raise ValueError("Feature-level count does not match S3C attention")

        batch, queries = query.shape[:2]
        total_points = sum(self.num_points_list)
        offsets = self.sampling_offsets(query).reshape(
            batch, queries, self.num_heads, total_points, 2
        )
        logits = self.attention_weights(query).reshape(batch, queries, self.num_heads, total_points)

        # Same expression and operation order as the local native attention.
        point_scale = self.num_points_scale.to(dtype=query.dtype).unsqueeze(-1)
        offset = offsets * point_scale * reference_points[:, :, None, :, 2:] * self.offset_scale
        locations = reference_points[:, :, None, :, :2] + offset
        grids = (2 * locations - 1).permute(0, 2, 1, 3, 4).flatten(0, 1)
        grids_by_level = grids.split(self.num_points_list, dim=-2)
        samples = []
        for level, (height, width) in enumerate(value_spatial_shapes):
            level_value = value[level].reshape(batch * self.num_heads, self.head_dim, height, width)
            samples.append(
                F.grid_sample(
                    level_value,
                    grids_by_level[level],
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                )
            )

        weights = self.s3c(
            query.reshape(batch, queries, self.num_heads, self.head_dim),
            samples,
            logits,
            reference_points,
            value_spatial_shapes,
        )
        weights = weights.permute(0, 2, 1, 3).reshape(
            batch * self.num_heads, 1, queries, total_points
        )
        weighted_samples = torch.cat(samples, dim=-1) * weights
        output = weighted_samples.sum(-1).reshape(batch, self.embed_dim, queries)
        return output.permute(0, 2, 1)


@register()
class S3CDEIM(DEIM):
    """DEIM composition with YAML-controlled calibration in selected layers."""

    __inject__ = ["backbone", "encoder", "decoder"]

    def __init__(
        self,
        backbone,
        encoder,
        decoder,
        use_s3c=False,
        s3c_hidden_dim=32,
        s3c_max_bias=0.5,
        s3c_layers=None,
    ):
        super().__init__(backbone, encoder, decoder)
        if not isinstance(use_s3c, bool):
            raise ValueError("use_s3c must be a YAML boolean")
        if (
            not isinstance(s3c_hidden_dim, int)
            or isinstance(s3c_hidden_dim, bool)
            or s3c_hidden_dim <= 0
        ):
            raise ValueError("s3c_hidden_dim must be a positive integer")
        if (
            not isinstance(s3c_max_bias, (int, float))
            or isinstance(s3c_max_bias, bool)
            or not math.isfinite(s3c_max_bias)
            or s3c_max_bias < 0
        ):
            raise ValueError("s3c_max_bias must be finite and nonnegative")
        self.use_s3c = use_s3c
        self.s3c_hidden_dim = s3c_hidden_dim
        self.s3c_max_bias = float(s3c_max_bias)
        selected = [1, 2] if s3c_layers is None else list(s3c_layers)
        if any(not isinstance(i, int) or isinstance(i, bool) for i in selected):
            raise ValueError("s3c_layers must contain integer decoder layer indices")
        if len(set(selected)) != len(selected):
            raise ValueError("s3c_layers must not contain duplicate indices")
        self.s3c_layers = selected
        if not use_s3c:
            # Do not initialize extra tensors or change any child modules.
            return
        if not selected:
            raise ValueError("Enabled S3C requires at least one decoder layer")
        layers = self.decoder.decoder.layers
        if any(i < 0 or i >= len(layers) for i in selected):
            raise ValueError("s3c_layers contains an out-of-range decoder layer")
        if any(i > self.decoder.decoder.eval_idx for i in selected):
            raise ValueError("S3C layers must be used by the configured inference decoder")
        for index in selected:
            original = layers[index].cross_attn
            layers[index].cross_attn = S3CMSDeformableAttention(
                original, hidden_dim=s3c_hidden_dim, max_bias=s3c_max_bias
            )


__all__ = ["S3CDEIM", "S3CMSDeformableAttention"]
