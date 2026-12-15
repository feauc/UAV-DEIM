"""TAQS variant for fixed-budget, full-image 1024 experiments."""

import torch
from torchvision.ops import batched_nms, box_convert

from .taqs import TAQS


class SmallPreservingTAQS(TAQS):
    def __init__(self, strength, tau, num_queries):
        super().__init__(strength, tau)
        self.num_queries = num_queries

    @torch.no_grad()
    def forward(self, logits, proposal_logits, valid_mask):
        ranks = super().forward(logits, proposal_logits, valid_mask)
        scores, labels = ranks.max(-1)
        k = self.num_queries
        pool = scores.topk(min(2 * k, scores.shape[1]), dim=1).indices
        whxy = proposal_logits.float().sigmoid()
        boxes = box_convert(whxy, "cxcywh", "xyxy")
        small = whxy[..., 2:].prod(-1) <= (32 / 1024) ** 2
        selected = torch.zeros_like(scores, dtype=torch.bool)
        for i, idx in enumerate(pool):
            keep = batched_nms(boxes[i, idx], scores[i, idx], labels[i, idx], 0.70)
            distinct = torch.zeros_like(idx, dtype=torch.bool)
            distinct[keep] = True
            # Exchange only overlapping non-small core boxes, lowest score first.
            replace = (~distinct[:k] & ~small[i, idx[:k]]).nonzero().flatten().flip(0)
            extra = keep[(keep >= k) & small[i, idx[keep]] & scores[i, idx[keep]].isfinite()]
            n = min(replace.numel(), extra.numel())
            selected[i, idx[:k]] = True
            selected[i, idx[replace[:n]]] = False
            selected[i, idx[extra[:n]]] = True
        return ranks.masked_fill(~selected.unsqueeze(-1), -torch.inf)
