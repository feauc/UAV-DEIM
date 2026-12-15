"""Extra training targets for the P4 box proposals used by TAQS."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torchvision.ops import box_convert, box_iou


@torch.no_grad()
def assign(gt, selected_boxes, available, height, width):
    # GT is normalized cxcywh in the 1024 training window, after clipping.
    gt = gt[(gt[:, 2:] > 0).all(1) & (gt[:, 2:].prod(1) <= (32 / 1024) ** 2)]
    if len(gt):
        iou = box_iou(
            box_convert(gt, "cxcywh", "xyxy"), box_convert(selected_boxes, "cxcywh", "xyxy")
        )
        gt = gt[iou.amax(1) < 0.5]
    xy = gt[:, :2] * gt.new_tensor([width, height])
    offsets = torch.arange(-1, 2, device=gt.device)
    dx, dy = torch.meshgrid(offsets, offsets, indexing="xy")
    neighbors = xy.floor().long()[:, None, :] + torch.stack([dx, dy], -1).reshape(1, 9, 2)
    x, y = neighbors.unbind(-1)
    ids = y.clamp(0, height - 1) * width + x.clamp(0, width - 1)
    ok = (x >= 0) & (x < width) & (y >= 0) & (y < height) & available[ids]
    distances = (neighbors + 0.5 - xy[:, None, :]).square().sum(-1).masked_fill(~ok, torch.inf)
    best, j = distances.min(1)
    valid = best.isfinite()
    ids = ids.gather(1, j[:, None]).flatten()[valid]
    # One regression target per cell. Resolve collisions by distance, then annotation order.
    order = best[valid].argsort(stable=True)
    order = order[ids[order].argsort(stable=True)]
    ids, gt = ids[order], gt[valid][order]
    first = torch.ones_like(ids, dtype=torch.bool)
    first[1:] = ids[1:] != ids[:-1]
    return ids[first], gt[first]


def small_proposal_loss(payload, targets):
    boxes, selected, available, height, width = payload
    total = boxes.sum() * 0.0
    count = 0
    for b, target in enumerate(targets):
        ids, gt = assign(target["boxes"].float(), selected[b], available[b], height, width)
        pred = boxes[b, ids]
        delta_xy = (pred[:, :2] - gt[:, :2]) * pred.new_tensor([width, height])
        delta_wh = pred[:, 2:].clamp_min(1e-6).log() - gt[:, 2:].clamp_min(1e-6).log()
        delta = torch.cat((delta_xy, delta_wh), -1)
        total = total + F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="sum") / 4
        count += len(ids)
    norm = boxes.new_tensor(float(count))
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(norm)
        norm /= dist.get_world_size()
    return total / norm.clamp_min(1.0)
