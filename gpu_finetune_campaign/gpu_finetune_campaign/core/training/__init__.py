"""Core training modules."""
from gpu_finetune_campaign.core.training.lora import get_lora_config, apply_lora
from gpu_finetune_campaign.core.training.trainer import MoETrainer
from gpu_finetune_campaign.core.training.metrics import MoEMetrics
from gpu_finetune_campaign.core.training.losses import (
    compute_router_aux_loss,
    compute_router_z_loss,
    compute_combined_loss,
    compute_expert_utilization,
    verify_loss_stability,
)

__all__ = [
    "get_lora_config",
    "apply_lora",
    "MoETrainer",
    "MoEMetrics",
    "compute_router_aux_loss",
    "compute_router_z_loss",
    "compute_combined_loss",
    "compute_expert_utilization",
    "verify_loss_stability",
]
