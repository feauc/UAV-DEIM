"""Checkpoint/monitoring additions; native model updates and reloads stay unchanged."""

import json
import math
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


def write_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def atomic_save(state, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


class FullRunSupport:
    def write_progress(self, stage, epoch):
        write_json(
            self.output_dir / "status.json",
            {
                "stage": stage,
                "epoch": epoch,
                "completed_epochs": getattr(self, "_completed", 0),
                "target_epochs": self.cfg.epoches,
                "pid": os.getpid(),
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "best": getattr(self, "_best_record", None),
                "automatic_early_stop": False,
            },
        )

    @staticmethod
    def rng_state():
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }

    @staticmethod
    def restore_rng(state):
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if state["cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])

    def capture_validation(self, epoch, stats):
        score = float(stats["coco_eval_bbox"][0])
        if not math.isfinite(score):
            raise RuntimeError("Nonfinite validation AP; stopping before the next epoch")
        previous = getattr(self, "_best_record", None)
        improved = previous is None or score > previous["AP"]
        if improved or epoch in (29, self.cfg.epoches - 1):
            state = self.state_dict()
            state.update(last_epoch=epoch, checkpoint_role="validated_model_before_native_reload")
            if improved:
                atomic_save(state, self.output_dir / "best.pth")
                self._best_record = {"epoch": epoch, "AP": score, "metrics": stats}
                write_json(self.output_dir / "best_val_metrics.json", self._best_record)
            if epoch in (29, self.cfg.epoches - 1):
                atomic_save(state, self.output_dir / f"evaluated_epoch_{epoch+1:03d}.pth")
                write_json(
                    self.output_dir / f"evaluated_epoch_{epoch+1:03d}.json",
                    {"epoch": epoch, "metrics": stats},
                )
        # A plateau is logged only; the schedule runs for all 56 epochs.
        if score > getattr(self, "_plateau_anchor", -1.0) + 0.002:
            self._plateau_anchor, self._plateau_epochs = score, 0
        else:
            self._plateau_epochs = getattr(self, "_plateau_epochs", 0) + 1
        self._latest_score = score
        if self._plateau_epochs == 5:
            print(
                "PLATEAU_NOTICE: 5 epochs without cumulative >0.2 AP-point gain; full-length run continues.",
                flush=True,
            )

    def save_epoch_end(self, epoch, top1, best_stat, best_stat_print):
        # Save after the native stage-2 reload, i.e. the state the next epoch uses.
        # Keep native self.last_epoch unchanged inside this run: only resume
        # metadata is corrected to the true loop epoch.
        state = self.state_dict()
        state.update(
            native_last_epoch=self.last_epoch,
            last_epoch=epoch,
            checkpoint_role="resume_state_after_native_reload",
            rng=self.rng_state(),
            run_control={
                "top1": top1,
                "best_stat": dict(best_stat),
                "best_stat_print": dict(best_stat_print),
                "best_record": self._best_record,
                "ema_decay": self.ema.decay if self.ema else None,
                "plateau_anchor": self._plateau_anchor,
                "plateau_epochs": self._plateau_epochs,
            },
        )
        atomic_save(state, self.output_dir / "last.pth")
        self._completed = epoch + 1
        if self.writer:
            self.writer.flush()
        self.write_progress("epoch_saved", epoch)
        print(
            f"EPOCH_SAVED completed={epoch+1}/{self.cfg.epoches} "
            f'val_AP={self._latest_score*100:.4f}% best_AP={self._best_record["AP"]*100:.4f}%',
            flush=True,
        )

    def pause_requested(self):
        return (self.output_dir / "pause.request").exists()
