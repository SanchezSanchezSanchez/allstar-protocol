"""Checkpoint save/restore with safetensors."""

import os
import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from safetensors.torch import save_file, load_file


class CheckpointManager:
    """Manages training checkpoints with rotation."""

    def __init__(self, output_dir: str, max_saves: int = 10):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_saves = max_saves
        self.checkpoint_history = []

    def save(
        self,
        step: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        metrics=None,
    ):
        """Save checkpoint. Rotates old ones beyond max_saves."""
        ckpt_dir = self.output_dir / f"checkpoint-{step}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Save model state dict (safetensors)
        model_path = ckpt_dir / "model.safetensors"
        save_file(model.state_dict(), str(model_path))

        # Save optimizer state
        optim_path = ckpt_dir / "optimizer.pt"
        torch.save(optimizer.state_dict(), optim_path)

        # Save scheduler state
        sched_path = ckpt_dir / "scheduler.pt"
        torch.save(scheduler.state_dict(), sched_path)

        # Save training metadata
        meta = {
            "step": step,
            "metrics": metrics.get_summary() if metrics else {},
        }
        with open(ckpt_dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

        self.checkpoint_history.append(str(ckpt_dir))

        # Rotate old checkpoints
        while len(self.checkpoint_history) > self.max_saves:
            old_ckpt = self.checkpoint_history.pop(0)
            self._remove_checkpoint(old_ckpt)

    def load_latest(
        self, model: nn.Module, optimizer: torch.optim.Optimizer, scheduler
    ) -> Optional[int]:
        """Load most recent checkpoint. Returns step or None."""
        if not self.checkpoint_history:
            # Scan for existing checkpoints
            ckpts = sorted(self.output_dir.glob("checkpoint-*"))
            if not ckpts:
                return None
            self.checkpoint_history = [str(c) for c in ckpts]

        latest = self.checkpoint_history[-1]
        model_path = os.path.join(latest, "model.safetensors")
        optim_path = os.path.join(latest, "optimizer.pt")
        sched_path = os.path.join(latest, "scheduler.pt")

        if os.path.exists(model_path):
            model.load_state_dict(load_file(model_path))
        if os.path.exists(optim_path):
            optimizer.load_state_dict(torch.load(optim_path))
        if os.path.exists(sched_path):
            scheduler.load_state_dict(torch.load(sched_path))

        with open(os.path.join(latest, "metadata.json")) as f:
            meta = json.load(f)

        return meta["step"]

    def _remove_checkpoint(self, path: str):
        """Remove old checkpoint directory."""
        import shutil

        if os.path.exists(path):
            shutil.rmtree(path)
