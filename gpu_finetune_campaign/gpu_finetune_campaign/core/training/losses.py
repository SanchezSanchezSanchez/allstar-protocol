"""MoE loss functions: aux_loss, z_loss, combined loss.

Standalone loss computations extracted from trainer for:
- Unit testing in isolation
- Reuse in MaxText/JAX training loop
- Monitoring dashboards (TensorBoard callbacks)

All functions are pure — no side effects, no class state.
"""

import torch
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


def compute_router_aux_loss(
    router_logits: torch.Tensor,
    num_experts: int = 129,
) -> torch.Tensor:
    """Load balancing loss for soft top-k MoE routing.

    Follows Switch Transformer formulation using coefficient of variation:
        aux_loss = CV(expert_usage)² = var(usage) / mean(usage)²

    Where expert_usage = mean(router_probs, dim=0) across the batch.

    This properly distinguishes balanced from imbalanced routing:
    - Uniform routing → aux_loss ≈ 0.0
    - Imbalanced routing → aux_loss >> 0.0

    Args:
        router_logits: [batch × seq_len, num_experts] — raw router scores
        num_experts: Total expert count (128 + 1 shared = 129 for Gemma 4 26B A4B)

    Returns:
        Scalar aux_loss tensor
    """
    router_probs = F.softmax(router_logits, dim=-1)

    # Expert usage: mean probability mass per expert
    expert_usage = router_probs.mean(dim=0)  # [num_experts]

    # Coefficient of variation squared
    mean_usage = expert_usage.mean()
    var_usage = expert_usage.var()
    aux_loss = var_usage / (mean_usage ** 2 + 1e-10)

    return aux_loss


def compute_router_z_loss(
    router_logits: torch.Tensor,
) -> torch.Tensor:
    """Z-loss: penalizes large router logits for numerical stability.

    z_loss = mean(router_logits²)

    Prevents router from producing extreme values that cause
    softmax overflow or gradient explosion. Should stay small.
    Spiking = unstable router, consider reducing LR.

    Args:
        router_logits: [batch × seq_len, num_experts] — raw router scores

    Returns:
        Scalar z_loss tensor
    """
    return torch.mean(router_logits ** 2)


def compute_combined_loss(
    ce_loss: torch.Tensor,
    router_logits: torch.Tensor,
    aux_loss_coef: float = 0.001,
    z_loss_coef: float = 0.001,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Combine cross-entropy, aux_loss, and z_loss into total loss.

    total_loss = ce_loss + aux_coef × aux_loss + z_coef × z_loss

    This is the canonical loss formula for MoE training.
    Both coefficients come from config — no hardcoded magic numbers.

    Args:
        ce_loss: Cross-entropy loss from language modeling head
        router_logits: Raw router scores [batch×seq, num_experts]
        aux_loss_coef: Weight for router balancing loss (default 0.001)
        z_loss_coef: Weight for router stability loss (default 0.001)

    Returns:
        (total_loss, breakdown_dict)
        breakdown_dict contains: ce_loss, aux_loss, z_loss, total_loss
    """
    aux_loss = compute_router_aux_loss(router_logits)
    z_loss = compute_router_z_loss(router_logits)

    total = ce_loss + aux_loss_coef * aux_loss + z_loss_coef * z_loss

    breakdown = {
        "ce_loss": ce_loss.item(),
        "aux_loss": aux_loss.item(),
        "z_loss": z_loss.item(),
        "total_loss": total.item(),
        "aux_loss_coef": aux_loss_coef,
        "z_loss_coef": z_loss_coef,
    }

    return total, breakdown


def compute_expert_utilization(router_logits: torch.Tensor) -> Dict:
    """Analyze expert utilization from router logits.

    Returns:
        Dict with:
            - active_experts: count of experts receiving >1% of tokens
            - expert_distribution: normalized usage per expert
            - entropy: routing entropy (higher = more balanced)
            - gini_coefficient: inequality measure (0=perfect, 1=collapsed)
    """
    router_probs = F.softmax(router_logits, dim=-1)
    num_experts = router_probs.shape[-1]

    # Expert usage distribution
    expert_usage = router_probs.mean(dim=0)  # [num_experts]
    expert_norm = expert_usage / (expert_usage.sum() + 1e-10)

    # Active experts (>1% threshold)
    active_experts = int(torch.sum(expert_norm > 0.01).item())

    # Entropy of routing distribution
    entropy = -torch.sum(expert_norm * torch.log(expert_norm + 1e-10)).item()
    max_entropy = torch.log(torch.tensor(float(num_experts))).item()
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

    # Gini coefficient (inequality measure)
    sorted_usage = torch.sort(expert_norm).values
    n = len(sorted_usage)
    index = torch.arange(1, n + 1, dtype=torch.float32)
    gini = (2.0 * torch.sum(index * sorted_usage) / (n * torch.sum(sorted_usage))) - (n + 1) / n

    return {
        "active_experts": active_experts,
        "total_experts": num_experts,
        "expert_distribution": expert_norm.tolist(),
        "entropy": entropy,
        "normalized_entropy": normalized_entropy,
        "gini_coefficient": gini.item(),
    }


def verify_loss_stability(
    ce_loss: float,
    aux_loss: float,
    z_loss: float,
    grad_norm: float,
    thresholds: Optional[Dict] = None,
) -> Dict:
    """Check if training metrics are within healthy ranges.

    Returns alert dict with pass/fail for each metric.
    Used for automated monitoring and early stopping.

    Args:
        ce_loss: Current cross-entropy loss
        aux_loss: Current router aux loss
        z_loss: Current router z loss
        grad_norm: Current gradient norm
        thresholds: Custom threshold overrides

    Returns:
        Alert dict with per-metric status
    """
    if thresholds is None:
        thresholds = {
            "z_loss_critical": 0.1,
            "gradient_norm_critical": 5.0,
            "aux_loss_warn_ratio": 0.1,  # aux_loss should be < 10% of ce_loss
        }

    alerts = {
        "ce_loss": {"value": ce_loss, "status": "ok"},
        "aux_loss": {"value": aux_loss, "status": "ok"},
        "z_loss": {"value": z_loss, "status": "ok"},
        "gradient_norm": {"value": grad_norm, "status": "ok"},
    }

    # Z-loss critical
    if z_loss > thresholds["z_loss_critical"]:
        alerts["z_loss"]["status"] = "CRITICAL"
        alerts["z_loss"]["action"] = "Reduce learning rate immediately"

    # Gradient norm critical
    if grad_norm > thresholds["gradient_norm_critical"]:
        alerts["gradient_norm"]["status"] = "CRITICAL"
        alerts["gradient_norm"]["action"] = "Check training instability"

    # Aux loss ratio
    if ce_loss > 0 and aux_loss / ce_loss > thresholds["aux_loss_warn_ratio"]:
        alerts["aux_loss"]["status"] = "WARN"
        alerts["aux_loss"]["action"] = "Expert imbalance detected"

    return alerts
