"""S3C: Sampled-feature Cross-Scale Calibration.

The motivation of consulting sampled content is related to Lite DETR's
key-aware deformable attention (CVPR 2023, arXiv:2303.07335). This module is
a research adaptation: bounded residual corrections to scale contributions,
retaining the original sampling locations and within-scale attention ratios.
It does not establish an accuracy improvement without a training comparison.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SampledScaleCalibration(nn.Module):
    """Calibrate point-attention logits using evidence pooled per scale.

    All heads and feature scales share this small MLP. The last linear layer
    starts at zero, so the initial output equals the original point softmax.
    The first backward pass trains that last layer; upstream MLP gradients
    may be zero until its weights become nonzero. No additional zero-valued
    multiplicative gate is used.

    Args:
        head_dim: Channels in one attention head.
        hidden_dim: Width of the shared calibration MLP.
        max_bias: Nonnegative bound on each scale's logit correction.
    """

    def __init__(self, head_dim, hidden_dim=32, max_bias=0.5):
        super().__init__()
        for name, number in [("head_dim", head_dim), ("hidden_dim", hidden_dim)]:
            if isinstance(number, bool) or not isinstance(number, int) or number <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(max_bias, bool):
            raise ValueError("max_bias must be finite and nonnegative")
        try:
            max_bias = float(max_bias)
        except (TypeError, ValueError) as error:
            raise ValueError("max_bias must be finite and nonnegative") from error
        if not math.isfinite(max_bias) or max_bias < 0:
            raise ValueError("max_bias must be finite and nonnegative")

        self.head_dim = head_dim
        self.hidden_dim = hidden_dim
        self.max_bias = max_bias
        self.q_norm = nn.LayerNorm(head_dim)
        self.z_norm = nn.LayerNorm(head_dim)
        self.mlp = nn.Sequential(
            nn.Linear(2 * head_dim + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, query, sampled_values, attention_logits, reference_points, spatial_shapes):
        """Return calibrated weights with shape ``[B, Q, heads, sum(K_l)]``.

        Args:
            query: Head-wise query, ``[B, Q, heads, head_dim]``.
            sampled_values: One tensor ``[B * heads, head_dim, Q, K_l]``
                per scale, in exactly the same order as ``spatial_shapes``.
                These are the features already sampled by the base attention.
            attention_logits: Original unnormalized point logits,
                ``[B, Q, heads, sum(K_l)]``.
            reference_points: Normalized ``cx, cy, w, h``, ``[B, Q, 1, 4]``.
            spatial_shapes: Feature height/width pairs ``[(H_l, W_l), ...]``.

        Each level is pooled using its original within-level point softmax.
        A shared bounded bias is then added to every point of that level,
        preserving all within-level relative attention weights. Only the
        relative contributions of feature levels change. No tensors are
        retained on the module, which also keeps EMA/deepcopy straightforward.
        """
        if query.ndim != 4 or query.shape[-1] != self.head_dim:
            raise ValueError("query must have shape [B, Q, heads, head_dim]")
        batch, queries, heads, channels = query.shape
        if attention_logits.ndim != 4 or attention_logits.shape[:3] != query.shape[:3]:
            raise ValueError("attention_logits must have shape [B, Q, heads, sum(K_l)]")
        if reference_points.shape != (batch, queries, 1, 4):
            raise ValueError("reference_points must have shape [B, Q, 1, 4]")
        if not sampled_values or len(sampled_values) != len(spatial_shapes):
            raise ValueError("sampled_values and spatial_shapes must have matching nonzero levels")

        point_counts = []
        for sampled in sampled_values:
            if sampled.ndim != 4 or sampled.shape[:3] != (batch * heads, channels, queries):
                raise ValueError("each sampled value must have shape [B * heads, head_dim, Q, K_l]")
            if sampled.shape[-1] <= 0:
                raise ValueError("each level needs at least one sampled point")
            point_counts.append(sampled.shape[-1])
        if sum(point_counts) != attention_logits.shape[-1]:
            raise ValueError("sampled point counts do not match attention_logits")

        # max_bias=0 is an exact bypass useful for controlled diagnostics.
        if self.max_bias == 0:
            return F.softmax(attention_logits, dim=-1)

        level_logits = attention_logits.split(point_counts, dim=-1)
        pooled = []
        for sampled, logits, count in zip(sampled_values, level_logits, point_counts):
            # Base grid_sample layout is B*heads, C, Q, K. Preserve its ordering.
            values = sampled.reshape(batch, heads, channels, queries, count).permute(0, 3, 1, 4, 2)
            weights = F.softmax(logits, dim=-1).unsqueeze(-1)
            pooled.append((weights * values).sum(dim=-2))
        evidence = torch.stack(pooled, dim=-2)  # B, Q, heads, levels, C
        levels = len(point_counts)
        query_features = self.q_norm(query).unsqueeze(-2).expand(-1, -1, -1, levels, -1)
        evidence_features = self.z_norm(evidence)

        # The logarithm operates in float32 for tiny/degenerate reference boxes.
        shapes = torch.as_tensor(spatial_shapes, dtype=torch.float32, device=query.device)
        if shapes.shape != (levels, 2):
            raise ValueError("spatial_shapes must have shape [levels, 2] in (height, width) order")
        wh = reference_points[..., 0, 2:].float()
        spans = wh.unsqueeze(-2) * shapes.flip(-1)  # B, Q, levels, (w*W_l, h*H_l)
        geometry = spans.clamp_min(1e-6).log().to(dtype=query_features.dtype)
        geometry = geometry.unsqueeze(2).expand(-1, -1, heads, -1, -1)

        features = torch.cat((query_features, evidence_features, geometry), dim=-1)
        level_bias = self.max_bias * torch.tanh(self.mlp(features).squeeze(-1))
        point_bias = torch.cat(
            [
                level_bias[..., level : level + 1].expand(-1, -1, -1, count)
                for level, count in enumerate(point_counts)
            ],
            dim=-1,
        )
        return F.softmax(attention_logits + point_bias.to(attention_logits.dtype), dim=-1)
