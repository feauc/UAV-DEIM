"""Offline tests for the release. No dataset, GPU, or checkpoint is required."""

import unittest
from pathlib import Path
from collections import Counter

import torch
import yaml
from torch.nn import functional as F

import dgaf_deim
import s3c_deim
import tinyperson_dataset
from engine.core import YAMLConfig
from modules.dgaf import DGAF
from modules.taqs import TAQS
from prepare_visdrone import stratify
from tinyperson_evaluation import merge_tiles

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def test_configs(self):
        paths = sorted((ROOT / "configs").glob("*/*.yml"))
        self.assertEqual(len(paths), 16)
        dirs = set()
        for p in paths:
            with self.subTest(config=p.name, dataset=p.parent.name):
                c = yaml.safe_load(p.read_text(encoding="utf8"))
                tiny = p.parent.name == "tinyperson"
                self.assertEqual(c["epoches"], 30 if tiny else 56)
                self.assertEqual(c["num_classes"], 1 if tiny else 10)
                self.assertEqual(c["eval_spatial_size"], [1024, 1024])
                self.assertEqual(c["DFINETransformer"]["num_queries"], 300)
                self.assertFalse(c["HybridEncoder"]["use_tde"])
                self.assertFalse(c["DEIMCriterion"]["use_scale_aware_loss"])
                self.assertNotIn(c["output_dir"], dirs)
                dirs.add(c["output_dir"])
                model = YAMLConfig(str(p)).model
                self.assertEqual(model.decoder.taqs is not None, p.stem not in ("A0", "H"))
                self.assertEqual(
                    len(getattr(model.encoder, "dgaf", {})), {"HQD": 2, "P4P3": 1}.get(p.stem, 0)
                )
                self.assertEqual(
                    len(model.encoder.input_proj), 2 if p.stem in {"A0", "Q", "Q_first"} else 3
                )
                if p.parent.name == "visdrone":
                    count = sum(x.numel() for x in model.parameters() if x.requires_grad)
                    self.assertEqual(count, {"HQD": 4461809, "HQ": 4097643}.get(p.stem, 3737611))

    def test_query_selection(self):
        logits = torch.zeros((1, 3, 2), requires_grad=True)
        boxes = torch.tensor(
            [[[0.0, 0.0, -4.0, -4.0], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, -6.0, -6.0]]]
        )
        mask = torch.tensor([[[True], [True], [False]]])
        rank = TAQS()(logits, boxes, mask)
        self.assertFalse(rank.requires_grad)
        self.assertTrue(torch.isneginf(rank[:, 2]).all())
        self.assertGreater(rank[0, 0, 0].item(), rank[0, 1, 0].item())
        self.assertTrue((logits == 0).all())

    def test_dgaf_identity_and_gradients(self):
        block = DGAF(channels=16, hidden_dim=8)
        high = torch.randn(2, 16, 4, 5, requires_grad=True)
        low = torch.randn(2, 16, 8, 10)
        y = block(high, low)
        torch.testing.assert_close(y, F.interpolate(high, size=(8, 10), mode="nearest"))
        y.square().mean().backward()
        for t in (block.offset.weight, block.refine[-1].weight, high):
            self.assertTrue(torch.isfinite(t.grad).all())
            self.assertGreater(float(t.grad.abs().sum()), 0)

    def test_hqd_forward(self):
        # 128x128 gives 336 candidates across P3/P4/P5, enough for 300 queries.
        cfg = YAMLConfig(str(ROOT / "configs/visdrone/HQD.yml"), eval_spatial_size=[128, 128])
        model = cfg.model.eval()
        calls = []
        handles = [
            layer.register_forward_hook(
                lambda module, args, result: calls.append(type(module).__name__)
            )
            for layer in model.modules()
            if isinstance(layer, (DGAF, TAQS))
        ]
        try:
            with torch.no_grad():
                result = model(torch.zeros(1, 3, 128, 128))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(result["pred_boxes"].shape, (1, 300, 4))
        self.assertEqual(result["pred_logits"].shape, (1, 300, 10))
        self.assertTrue(torch.isfinite(result["pred_logits"]).all())
        self.assertEqual(Counter(calls), {"DGAF": 2, "TAQS": 1})

    def test_half_split(self):
        counts = {i: Counter({i % 10: i + 1}) for i in range(47)}
        a, _ = stratify(counts, counts)
        b, _ = stratify(reversed(sorted(counts)), counts)
        self.assertEqual(a, b)
        self.assertEqual(len(set(a)), 23)

    def test_merge_in_original_coordinates(self):
        pred = {
            1: {
                "boxes": torch.tensor([[5.0, 4.0, 10.0, 12.0]]),
                "labels": torch.tensor([0]),
                "scores": torch.tensor([0.99]),
            }
        }
        tiles = {
            "images": [
                {
                    "id": 1,
                    "source_image_id": 11,
                    "corner": [20, 30, 36, 46],
                    "content_size": [16, 16],
                }
            ]
        }
        result = merge_tiles(pred, tiles, {"images": [{"id": 11}]})
        self.assertEqual(result[0]["image_id"], 11)
        self.assertEqual(result[0]["bbox"], [25.0, 34.0, 5.0, 8.0])


if __name__ == "__main__":
    unittest.main()
