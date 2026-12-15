"""DEIM adapter for virtual TinyPerson tiles; imported by train_tinyperson.py."""

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageStat
from engine.core import register
from engine.data.dataset.coco_dataset import CocoDetection


@register()
class TinyPersonTiles(CocoDetection):
    __inject__ = ["transforms"]
    __share__ = ["remap_mscoco_category"]

    def __init__(
        self, img_folder, ann_file, transforms, return_masks=False, remap_mscoco_category=False
    ):
        assert not return_masks and not remap_mscoco_category
        super().__init__(img_folder, ann_file, transforms, return_masks, remap_mscoco_category)

    def _load_image(self, image_id):
        meta = self.coco.loadImgs(image_id)[0]
        path = (Path(self.root) / meta["file_name"]).resolve()
        assert path.is_relative_to(Path(self.root).resolve()), "Unsafe image path"
        with Image.open(path) as image:
            crop = image.convert("RGB").crop(meta["corner"])
        expected = tuple(meta["content_size"])
        assert crop.size == expected
        fill = tuple(int(x) for x in ImageStat.Stat(crop).mean)
        canvas = Image.new("RGB", (meta["width"], meta["height"]), fill)
        canvas.paste(crop, (0, 0))
        if meta.get("erase_boxes"):
            original = canvas.copy()
            draw = ImageDraw.Draw(canvas)
            for x, y, w, h in meta["erase_boxes"]:
                rect = (
                    max(0, math.floor(x)),
                    max(0, math.floor(y)),
                    min(meta["width"] - 1, math.ceil(x + w) - 1),
                    min(meta["height"] - 1, math.ceil(y + h) - 1),
                )
                draw.rectangle(rect, fill=fill)
            # Do not erase a valid annotated person overlapping an ignored region.
            for a in self.coco.imgToAnns[image_id]:
                if not a.get("iscrowd"):
                    x, y, w, h = a["bbox"]
                    rect = (
                        max(0, math.floor(x)),
                        max(0, math.floor(y)),
                        min(meta["width"], math.ceil(x + w)),
                        min(meta["height"], math.ceil(y + h)),
                    )
                    canvas.paste(original.crop(rect), rect[:2])
        return canvas
