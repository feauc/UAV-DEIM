"""Registry extension for DEIM's three-element Compose sample."""
import torch
from torch import nn
from engine.core import register
from engine.data._misc import convert_to_tv_tensor


def origin(center, length, side):
    # PIL.crop fills outside the source with black. Symmetric pad on the short axis.
    if length < side:
        return -((side - length) // 2)
    return min(max(round(center - side / 2), 0), length - side)


@register()
class VisDroneTrainCrop1024(nn.Module):
    def __init__(self, size=1024, min_visible=0.5, min_side=1.0):
        super().__init__()
        if type(size) is not int or size <= 0 or not 0 < min_side <= size or not 0 <= min_visible <= 1:
            raise ValueError('invalid crop thresholds')
        self.size, self.min_visible, self.min_side = size, min_visible, min_side

    def forward(self, sample):
        image, t, dataset = sample
        if 'masks' in t or 'keypoints' in t:
            raise ValueError('VisDroneTargetCrop is for bbox detection only')
        if t['boxes'].format.value.lower() != 'xyxy':
            raise ValueError('put VisDroneTargetCrop before ConvertBoxes')
        b = t['boxes'].as_subclass(torch.Tensor)
        w, h = image.size
        side = self.size
        wh = b[:, 2:] - b[:, :2]
        eligible = torch.where((wh >= self.min_side).all(1) & (t['iscrowd'] == 0))[0]
        anchor = None
        if len(eligible):
            # Use the DataLoader worker's torch RNG; do not reseed per image or epoch.
            anchor = int(eligible[torch.randint(len(eligible), ()).item()])
            cx, cy = ((b[anchor, :2] + b[anchor, 2:]) / 2).tolist()
        else:
            cx, cy = w/2, h/2
        x, y = origin(cx, w, side), origin(cy, h, side)
        image = image.crop((x, y, x+side, y+side))
        clipped = (b - b.new_tensor((x, y, x, y))).clamp(0, side)
        dims = clipped[:, 2:] - clipped[:, :2]
        area = dims.prod(1)
        valid = (dims >= self.min_side).all(1)
        keep = valid & (area >= self.min_visible * wh.prod(1)) & (t['iscrowd'] == 0)
        if anchor is not None:
            keep[anchor] = valid[anchor]  # keep even an oversized anchor's visible fragment
        out = dict(t)
        out['boxes'] = convert_to_tv_tensor(clipped[keep], 'boxes', spatial_size=(side, side))
        out['labels'], out['iscrowd'], out['area'] = t['labels'][keep], t['iscrowd'][keep], area[keep]
        out['source_size'] = t['orig_size']  # DEIM order: [width, height]
        out['orig_size'] = t['orig_size'].new_tensor([side, side])
        out['crop_xy'] = t['orig_size'].new_tensor([x, y])  # before optional horizontal flip
        return image, out, dataset
