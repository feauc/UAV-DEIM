"""Isolated TinyPerson training adapter. No modifications to historical DEIM runs.

All variants share the local grouped split, virtual 1024 tiles, original-image
TinyPerson AP evaluation and 30-epoch schedule. Test is an explicit final action.
"""

import argparse
import copy
import hashlib
import json
import math
from filelock import FileLock
import os
from pathlib import Path

for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
    os.environ[key] = "1"
import torch
import tinyperson_dataset
import dgaf_deim
from engine.core import YAMLConfig
from engine.misc import dist_utils
from engine.solver._solver import BaseSolver
from engine.solver.det_engine import train_one_epoch
from engine.optim.lr_scheduler import FlatCosineLRScheduler
from pyramid_transfer import PyramidTransfer
from visdrone_run_support import FullRunSupport, atomic_save, write_json
from tinyperson_evaluation import evaluate_tiny

ROOT = Path(__file__).resolve().parent
VARIANTS = ("A0", "Q", "HQ", "HQD")


class TinyConfig(YAMLConfig):
    @property
    def evaluator(self):
        # BaseSolver may initialize its default evaluator; actual evaluation is
        # the original-coordinate TinyPerson evaluator below, never tile COCO AP.
        return None


class TinySolver(BaseSolver):
    def _adjust_head_parameters(self, current, pretrained):
        for key, tensor in current.items():
            if key not in pretrained:
                continue
            if "score_head" in key and key.endswith(("weight", "bias")):
                assert tensor.shape[0] == 1 and pretrained[key].shape[0] == 80
                pretrained[key] = pretrained[key][:1].clone()  # COCO person = label 0
            elif key == "decoder.denoising_class_embed.weight":
                assert tensor.shape[0] == 2 and pretrained[key].shape[0] == 81
                pretrained[key] = pretrained[key][[0, 80]].clone()
        return pretrained

    def load_tuning_state(self, path):
        if self.cfg.yaml_cfg["DFINETransformer"]["num_levels"] == 3:
            PyramidTransfer.load_tuning_state(self, path)
        else:
            state = torch.load(path, map_location="cpu", weights_only=False)
            source = dict(state["ema"]["module"] if "ema" in state else state["model"])
            current = self.model.state_dict()
            source = self._adjust_head_parameters(current, source)
            matched, info = self._matched_state(current, source)
            self.model.load_state_dict(matched, strict=False)
            write_json(
                Path(self.cfg.output_dir) / "pretrained_transfer.json",
                {
                    "policy": "native two-scale COCO; person class row 0",
                    "loaded_tensors": len(matched),
                    "details": info,
                },
            )
        # The legacy semantic loader catches head exceptions; fail explicitly if
        # person transfer was skipped rather than silently using random heads.
        state = torch.load(path, map_location="cpu", weights_only=False)
        source = state["ema"]["module"] if "ema" in state else state["model"]
        for key, value in self.model.state_dict().items():
            if "score_head" in key and key.endswith(("weight", "bias")):
                assert torch.equal(value.cpu(), source[key][:1]), (
                    "Person initialization failed: " + key
                )


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def preflight(config):
    c = TinyConfig(str(config)).yaml_cfg
    audit_path = ROOT / c["tinyperson"]["data_audit"]
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert c["num_classes"] == 1 and not c["remap_mscoco_category"]
    assert c["epoches"] > 0 and c["eval_spatial_size"] == [audit["tile_size"]] * 2
    assert not c["use_amp"] and not c["HybridEncoder"]["use_tde"]
    assert not c["DEIMCriterion"]["use_scale_aware_loss"]
    assert c["tinyperson"]["selection_metric"] == "AP50_tiny"
    assert not c["tinyperson"]["early_stopping"] and not c["tinyperson"]["stage2_reload"]
    assert c["seed"] == c["tinyperson"]["seed"] == audit["seed"]
    for split in ("train", "val"):
        dataset = c[split + "_dataloader"]["dataset"]
        assert dataset["type"] == "TinyPersonTiles"
        assert (ROOT / dataset["ann_file"]).resolve() == (
            audit_path.parent / (split + "_tiles.json")
        ).resolve()
        assert (ROOT / dataset["img_folder"]).resolve() == Path(audit["raw_root"]).resolve()
    for split in ("val", "test"):
        assert (ROOT / c["tinyperson"][split + "_original"]).resolve() == (
            audit_path.parent / (split + "_original.json")
        ).resolve()
    for name, digest in audit["prepared_sha256"].items():
        assert sha(audit_path.parent / name) == digest, "Changed prepared annotations: " + name
    for name, digest in audit["image_sha256"].items():
        assert sha(Path(audit["raw_root"]) / name) == digest, "Changed extracted image: " + name
    weights = Path(c["tinyperson"]["pretrained"])
    assert weights.is_file()
    out = (ROOT / c["output_dir"]).resolve()
    assert out.is_relative_to(ROOT / "runs")
    sources = [
        "train_tinyperson.py",
        "tinyperson_dataset.py",
        "tinyperson_evaluation.py",
        "pyramid_transfer.py",
        "visdrone_run_support.py",
        "engine/solver/_solver.py",
        "engine/solver/det_engine.py",
        "engine/optim/lr_scheduler.py",
        "engine/deim/dfine_decoder.py",
        "engine/deim/hybrid_encoder.py",
        "engine/deim/deim_criterion.py",
        "engine/backbone/hgnetv2.py",
        "engine/data/dataset/coco_dataset.py",
        "engine/data/dataloader.py",
        "dgaf_deim.py",
        "modules/dgaf.py",
        "modules/taqs.py",
        "third_party/tinyperson/cocoeval.py",
    ]
    plan = {
        "config": c,
        "config_sha256": sha(config),
        "data_audit_sha256": sha(audit_path),
        "weights_sha256": sha(weights),
        "source_sha256": {name: sha(ROOT / name) for name in sources},
        "selection_metric": "AP50_tiny",
        "test_used_for_selection": False,
        "output_dir": str(out),
    }
    return c, plan


def make_solver(config, out, device, weights=None, resume=None):
    out.mkdir(parents=True, exist_ok=True)
    cfg = TinyConfig(
        str(config),
        output_dir=str(out),
        device=device,
        HGNetv2={"pretrained": False},
        tuning=str(weights) if weights else None,
        resume=str(resume) if resume else None,
    )
    solver = TinySolver(cfg)
    solver.train()
    return solver


def smoke(config, c, device):
    out = ROOT / "runs" / "checks" / ("tinyperson_" + c["tinyperson"]["variant"] + "_smoke")
    dist_utils.setup_distributed(seed=c["seed"])
    solver = make_solver(config, out, device, c["tinyperson"]["pretrained"])
    try:
        solver.train_dataloader.set_epoch(0)
        samples, targets = next(iter(solver.train_dataloader))
        assert list(samples.shape) == [2, 3, 1024, 1024]
        assert all((t["labels"] == 0).all() for t in targets)
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        calls = {}
        handles = []

        def count(name):
            def hook(module, inputs, outputs):
                calls[name] = calls.get(name, 0) + 1

            return hook

        if solver.model.decoder.taqs is not None:
            handles.append(solver.model.decoder.taqs.register_forward_hook(count("TAQS")))
        for name, module in getattr(solver.model.encoder, "dgaf", {}).items():
            handles.append(module.register_forward_hook(count("DGAF_" + name)))
        solver.model.train()
        solver.criterion.train()
        outputs = solver.model(samples, targets=targets)
        losses = solver.criterion(
            outputs,
            targets,
            epoch=0,
            step=0,
            global_step=0,
            epoch_step=len(solver.train_dataloader),
        )
        loss = sum(losses.values())
        assert torch.isfinite(loss)
        loss.backward()
        assert all(
            torch.isfinite(p.grad).all() for p in solver.model.parameters() if p.grad is not None
        )
        assert solver.model.encoder.input_proj[0][0].weight.grad.abs().sum() > 0
        dgaf_grad = {}
        optimized = {id(p) for group in solver.optimizer.param_groups for p in group["params"]}
        assert all(id(p) in optimized for p in solver.model.parameters() if p.requires_grad)
        assert set(solver.ema.module.state_dict()) == set(solver.model.state_dict())
        for name, module in getattr(solver.model.encoder, "dgaf", {}).items():
            values = {
                k: float(p.grad.abs().sum())
                for k, p in module.named_parameters()
                if p.grad is not None
            }
            assert sum(values.values()) > 0
            dgaf_grad[name] = values
        for handle in handles:
            handle.remove()
        variant = c["tinyperson"]["variant"]
        assert bool(calls.get("TAQS")) == c["DFINETransformer"]["use_taqs"]
        assert bool(dgaf_grad) == (variant == "DGAF")
        # Real validation input and model output, in the same declared resolution.
        solver.model.eval()
        with torch.no_grad():
            val_samples, val_targets = next(iter(solver.val_dataloader))
            prediction = solver.model(val_samples.to(device))
            decoded = solver.postprocessor(
                prediction, torch.stack([t["orig_size"] for t in val_targets]).to(device)
            )
            assert len(decoded) == len(val_targets) and all(
                torch.isfinite(d["boxes"]).all() for d in decoded
            )
        result = {
            "variant": variant,
            "loss": float(loss.detach()),
            "batch_shape": list(samples.shape),
            "positive_boxes_in_batch": [len(t["boxes"]) for t in targets],
            "module_calls": calls,
            "DGAF_gradient_abs_sum": dgaf_grad,
            "backward_finite": True,
            "validation_forward": True,
            "parameters": sum(p.numel() for p in solver.model.parameters() if p.requires_grad),
            "all_trainable_parameters_in_optimizer": True,
            "ema_keys_match": True,
            "optimizer_steps": 0,
            "formal_training_started": False,
        }
        write_json(out / "result.json", result)
        print("SMOKE_OK", json.dumps(result), flush=True)
    finally:
        if solver.writer:
            solver.writer.close()
        dist_utils.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="HQD")
    parser.add_argument("--config")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-only", action="store_true")
    modes.add_argument("--smoke-check", action="store_true")
    modes.add_argument("--evaluate-test", action="store_true")
    modes.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(2)
    if not __debug__:
        raise RuntimeError("Run without -O to keep validation checks enabled.")
    config = (
        Path(args.config).resolve()
        if args.config
        else ROOT / f"configs/tinyperson/{args.variant}.yml"
    )
    c, plan = preflight(config)
    print("PREFLIGHT_OK", json.dumps({k: v for k, v in plan.items() if k != "config"}), flush=True)
    if args.check_only:
        return
    assert args.device == "cpu" or torch.cuda.is_available(), "CUDA unavailable"
    if args.smoke_check:
        smoke(config, c, args.device)
        return
    out = Path(plan["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(out / "run.lock"))
    lock.acquire(timeout=0)
    solver = None
    try:
        dist_utils.setup_distributed(seed=c["seed"])
        if args.evaluate_test:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            assert json.loads((out / "status.json").read_text())["stage"] == "complete"
            assert json.loads((out / "experiment.json").read_text())["protocol"] == plan
            cfg = TinyConfig(
                str(config),
                val_dataloader={
                    "dataset": {"ann_file": "./dataset/tinyperson/prepared/test_tiles.json"}
                },
            )
            model = cfg.model.to(args.device)
            payload = torch.load(out / "best.pth", map_location="cpu", weights_only=False)
            model.load_state_dict(
                payload["ema"]["module"] if "ema" in payload else payload["model"]
            )
            metrics = evaluate_tiny(
                model,
                cfg.postprocessor,
                cfg.val_dataloader,
                c["tinyperson"]["test_original"],
                args.device,
                out / "test_predictions.json",
            )
            write_json(
                out / "test_metrics.json",
                {
                    "selected_by": "validation AP50_tiny",
                    "epoch": payload["last_epoch"],
                    "metrics": metrics,
                },
            )
            return
        if args.resume:
            assert (
                json.loads((out / "experiment.json").read_text())["protocol"] == plan
            ), "Changed resume protocol"
            payload = torch.load(out / "last.pth", map_location="cpu", weights_only=False)
            assert payload["last_epoch"] + 1 < c["epoches"], "Training already complete"
            assert payload["checkpoint_role"] == "tiny_epoch_end"
            rows = [json.loads(l) for l in (out / "log.txt").read_text().splitlines() if l.strip()]
            assert [row["epoch"] for row in rows] == list(range(payload["last_epoch"] + 1))
            (out / "pause.request").unlink(missing_ok=True)
            best = payload["tiny_best"]
        else:
            if any(
                (out / name).exists()
                for name in ("experiment.json", "log.txt", "best.pth", "last.pth")
            ):
                raise FileExistsError("Output exists. Use --resume for interrupted runs.")
            assert not (out / "pause.request").exists()
            payload = None
            best = None
            write_json(out / "experiment.json", {"protocol": plan})
        solver = make_solver(
            config,
            out,
            args.device,
            None if payload else c["tinyperson"]["pretrained"],
            out / "last.pth" if payload else None,
        )
        scheduler = FlatCosineLRScheduler(
            solver.optimizer,
            c["lr_gamma"],
            len(solver.train_dataloader),
            c["epoches"],
            c["warmup_iter"],
            c["flat_epoch"],
            c["no_aug_epoch"],
        )
        if payload:
            FullRunSupport.restore_rng(payload["rng"])
        start = payload["last_epoch"] + 1 if payload else 0
        for epoch in range(start, c["epoches"]):
            write_json(
                out / "status.json",
                {
                    "stage": "training",
                    "epoch": epoch,
                    "completed_epochs": epoch,
                    "target_epochs": c["epoches"],
                    "pid": os.getpid(),
                    "best": best,
                },
            )
            solver.train_dataloader.set_epoch(epoch)
            train_stats = train_one_epoch(
                True,
                scheduler,
                solver.model,
                solver.criterion,
                solver.train_dataloader,
                solver.optimizer,
                solver.device,
                epoch,
                max_norm=c["clip_max_norm"],
                print_freq=c["print_freq"],
                ema=solver.ema,
                scaler=None,
                writer=solver.writer,
            )
            metrics = evaluate_tiny(
                solver.ema.module if solver.ema else solver.model,
                solver.postprocessor,
                solver.val_dataloader,
                c["tinyperson"]["val_original"],
                solver.device,
            )
            score = metrics["AP50_tiny"]
            assert score is not None and math.isfinite(score)
            improved = best is None or score > best["AP50_tiny"]
            if improved:
                best = {"epoch": epoch, "AP50_tiny": score, "metrics": metrics}
            solver.last_epoch = epoch
            state = solver.state_dict()
            state.update(
                checkpoint_role="tiny_epoch_end", rng=FullRunSupport.rng_state(), tiny_best=best
            )
            if improved:
                atomic_save(state, out / "best.pth")
                write_json(out / "best_val_metrics.json", best)
            atomic_save(state, out / "last.pth")
            with (out / "log.txt").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"epoch": epoch, "train": train_stats, "val": metrics}) + "\n")
            stage = (
                "complete"
                if epoch + 1 == c["epoches"]
                else ("paused" if (out / "pause.request").exists() else "epoch_complete")
            )
            write_json(
                out / "status.json",
                {
                    "stage": stage,
                    "epoch": epoch,
                    "completed_epochs": epoch + 1,
                    "target_epochs": c["epoches"],
                    "pid": os.getpid(),
                    "best": best,
                },
            )
            if stage in ("complete", "paused"):
                print("RUN_" + stage.upper(), out, flush=True)
                break
    except BaseException as error:
        write_json(out / "failure.json", {"error": repr(error), "pid": os.getpid()})
        raise
    finally:
        if solver is not None and solver.writer:
            solver.writer.close()
        dist_utils.cleanup()
        lock.release()


if __name__ == "__main__":
    main()
