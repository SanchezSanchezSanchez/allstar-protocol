"""Custom trainer with MoE aux_loss/z_loss handling."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple
from tqdm import tqdm

from gpu_finetune_campaign.core.training.metrics import MoEMetrics
from gpu_finetune_campaign.core.training.checkpointing import CheckpointManager
from gpu_finetune_campaign.core.training.losses import (
    compute_router_aux_loss,
    compute_router_z_loss,
    compute_expert_utilization,
    verify_loss_stability,
)


class MoETrainer:
    """Training loop for Gemma 4 MoE with proper aux_loss/z_loss integration.

    Loss: total = cross_entropy + aux_coef * aux_loss + z_coef * z_loss
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LambdaLR,
        train_loader: DataLoader,
        eval_loader: DataLoader,
        moe_config: Dict,
        training_config: Dict,
        device: torch.device,
        dry_run: bool = False,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.device = device

        # MoE coefficients from config — no hardcoded magic numbers
        self.aux_loss_coef = moe_config["router_aux_loss_coef"]
        self.z_loss_coef = moe_config["router_z_loss_coefficient"]
        self.output_router_logits = moe_config["output_router_logits"]

        # Training config
        self.max_steps = training_config["max_steps"]
        self.max_grad_norm = training_config["max_grad_norm"]
        self.gradient_accumulation = training_config["gradient_accumulation_steps"]
        self.dry_run = dry_run

        self.metrics = MoEMetrics()
        self.checkpointer = None  # Set via set_checkpointer()

    def set_checkpointer(self, checkpointer: CheckpointManager):
        self.checkpointer = checkpointer

    def compute_loss(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict]:
        """Forward pass with MoE loss combination.

        SEAM: If HuggingFace returns aux_loss directly, use it.
        Otherwise compute from router_logits manually.
        """
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            labels=batch["labels"],
            output_router_logits=self.output_router_logits,
        )

        ce_loss = outputs.loss
        aux_loss = None
        z_loss = None

        # Check if HF already combined aux_loss
        if hasattr(outputs, "aux_loss") and outputs.aux_loss is not None:
            aux_loss = outputs.aux_loss
        elif hasattr(outputs, "router_logits") and outputs.router_logits is not None:
            # SEAM: Manual computation fallback
            # HF's Gemma 4 may not return aux_loss — compute from logits
            aux_loss = self._compute_aux_loss(outputs.router_logits)

        # Z-loss: penalizes large router logits for numerical stability
        if hasattr(outputs, "router_logits") and outputs.router_logits is not None:
            z_loss = self._compute_z_loss(outputs.router_logits)

        total_loss = ce_loss
        if aux_loss is not None:
            total_loss = total_loss + self.aux_loss_coef * aux_loss
        if z_loss is not None:
            total_loss = total_loss + self.z_loss_coef * z_loss

        info = {
            "ce_loss": ce_loss.item(),
            "aux_loss": aux_loss.item() if aux_loss is not None else None,
            "z_loss": z_loss.item() if z_loss is not None else None,
            "total_loss": total_loss.item(),
        }

        return total_loss, info

    def _compute_aux_loss(self, router_logits: torch.Tensor) -> torch.Tensor:
        """Load balancing loss — delegates to standalone losses module."""
        return compute_router_aux_loss(router_logits)

    def _compute_z_loss(self, router_logits: torch.Tensor) -> torch.Tensor:
        """Z-loss — delegates to standalone losses module."""
        return compute_router_z_loss(router_logits)

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict:
        """Single training step with gradient accumulation."""
        total_loss, info = self.compute_loss(batch)

        # Scale loss for gradient accumulation
        scaled_loss = total_loss / self.gradient_accumulation
        scaled_loss.backward()

        return info

    def train(self):
        """Full training loop."""
        self.model.train()
        step = 0
        accumulated_steps = 0

        pbar = tqdm(range(self.max_steps), desc="Training")

        while step < self.max_steps:
            for batch in self.train_loader:
                if step >= self.max_steps:
                    break

                # Move to device
                batch = {k: v.to(self.device) for k, v in batch.items()}

                loss_info = self.train_step(batch)
                accumulated_steps += 1

                # Gradient accumulation
                if accumulated_steps % self.gradient_accumulation == 0:
                    # Gradient clipping
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    accumulated_steps = 0

                    # Record metrics
                    grad_norm_val = (
                        grad_norm.item()
                        if isinstance(grad_norm, torch.Tensor)
                        else grad_norm
                    )
                    self.metrics.record_step(
                        step=step,
                        train_loss=loss_info["total_loss"],
                        aux_loss=loss_info["aux_loss"],
                        z_loss=loss_info["z_loss"],
                        gradient_norm=grad_norm_val,
                    )

                    # SEAM: Expert utilization monitoring (requires router_logits access)
                    # if hasattr(outputs, 'router_logits') and outputs.router_logits is not None:
                    #     util = compute_expert_utilization(outputs.router_logits.detach().cpu().numpy())
                    #     self.metrics.record_step(..., expert_utilization=util['active_experts'])

                    # SEAM: Loss stability alerts
                    # alerts = verify_loss_stability(
                    #     ce_loss=loss_info["ce_loss"],
                    #     aux_loss=loss_info["aux_loss"] or 0,
                    #     z_loss=loss_info["z_loss"] or 0,
                    #     grad_norm=grad_norm_val,
                    # )
                    # for metric, alert in alerts.items():
                    #     if alert["status"] != "ok":
                    #         print(f"[ALERT] {metric}: {alert['status']} — {alert.get('action', '')}")

                    # Logging
                    if step % 10 == 0:  # log_steps from config
                        summary = self.metrics.get_summary()
                        pbar.set_postfix(
                            loss=f"{summary['avg_train_loss']:.4f}"
                            if summary["avg_train_loss"]
                            else "N/A",
                            aux=f"{summary['avg_router_aux_loss']:.4f}"
                            if summary["avg_router_aux_loss"]
                            else "N/A",
                        )

                    # Checkpointing
                    if self.checkpointer and step % 500 == 0 and step > 0:
                        self.checkpointer.save(
                            step=step,
                            model=self.model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            metrics=self.metrics,
                        )

                    step += 1
                    pbar.update(1)

        pbar.close()
        return self.metrics

    def evaluate(self) -> Dict:
        """Run evaluation pass."""
        self.model.eval()
        total_loss = 0
        n_batches = 0

        with torch.no_grad():
            for batch in self.eval_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                _, info = self.compute_loss(batch)
                total_loss += info["total_loss"]
                n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        self.metrics.record_eval(avg_loss)
        self.model.train()

        return {"eval_loss": avg_loss}


# ─── SEAM: Dry-run mode for validation ─────────────────────────────

def create_dummy_batch(
    seq_len: int = 2048, batch_size: int = 2, vocab_size: int = 262144
) -> Dict[str, torch.Tensor]:
    """Create dummy batch for dry-run testing."""
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
    labels = input_ids.clone()
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
