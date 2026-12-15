"""Opt-in DGAF model. Original engine files and checkpoint keys are preserved.

The encoder forward follows the local HybridEncoder (DEIM authors, 2024),
with only its selected FPN upsampling calls replaced by DGAF.
"""

import copy
import torch
from torch import nn
from torch.nn import functional as F
from engine.core import register
from engine.deim.deim import DEIM
from engine.deim.hybrid_encoder import HybridEncoder
from modules.dgaf import DGAF


class DGAFHybridEncoder(HybridEncoder):
    @classmethod
    def from_encoder(cls, original, hidden_dim, max_offset, levels):
        if type(original) is not HybridEncoder:
            raise TypeError("DGAF expects the unmodified local HybridEncoder")
        # Copy the already-initialized encoder. No reinitialization, no extra
        # nesting in state_dict, and no modifications to any other model instance.
        result = copy.deepcopy(original)
        result.__class__ = cls
        with torch.random.fork_rng(devices=[]):
            result.dgaf = nn.ModuleDict(
                {str(i): DGAF(original.hidden_dim, hidden_dim, max_offset) for i in levels}
            )
        return result

    def forward(self, feats):
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]
        if self.tde is not None:
            proj_feats[self.tde_level] = self.tde(proj_feats[self.tde_level])
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature
                    ).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f"pos_embed{enc_ind}", None).to(src_flatten.device)
                memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = (
                    memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()
                )
        inner_outs = [proj_feats[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            fusion_idx = len(self.in_channels) - 1 - idx
            feat_heigh = self.lateral_convs[fusion_idx](inner_outs[0])
            feat_low = proj_feats[idx - 1]
            inner_outs[0] = feat_heigh
            if str(fusion_idx) in self.dgaf:
                upsample_feat = self.dgaf[str(fusion_idx)](feat_heigh, feat_low)
            else:
                upsample_feat = F.interpolate(feat_heigh, scale_factor=2.0, mode="nearest")
            inner_out = self.fpn_blocks[fusion_idx](torch.concat([upsample_feat, feat_low], dim=1))
            inner_outs.insert(0, inner_out)
        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            downsample_feat = self.downsample_convs[idx](outs[-1])
            outs.append(
                self.pan_blocks[idx](torch.concat([downsample_feat, inner_outs[idx + 1]], dim=1))
            )
        return outs


@register()
class DGAFDEIM(DEIM):
    __inject__ = ["backbone", "encoder", "decoder"]

    def __init__(
        self,
        backbone,
        encoder,
        decoder,
        use_dgaf=False,
        dgaf_hidden_dim=64,
        dgaf_max_offset=1.0,
        dgaf_levels=None,
    ):
        super().__init__(backbone, encoder, decoder)
        self.use_dgaf = use_dgaf
        self.dgaf_levels = [0, 1] if dgaf_levels is None else list(dgaf_levels)
        if len(set(self.dgaf_levels)) != len(self.dgaf_levels) or any(
            type(i) is not int or not 0 <= i < len(encoder.in_channels) - 1
            for i in self.dgaf_levels
        ):
            raise ValueError("Invalid FPN fusion indices")
        if use_dgaf:
            if not self.dgaf_levels:
                raise ValueError("Enabled DGAF needs at least one fusion level")
            self.encoder = DGAFHybridEncoder.from_encoder(
                encoder, dgaf_hidden_dim, dgaf_max_offset, self.dgaf_levels
            )
