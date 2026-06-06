"""MoE-aware metrics: expert utilization, router health, gradient tracking."""

from dataclasses import dataclass, field
from typing import Dict, List
import numpy as np


@dataclass
class MoEMetrics:
    """Tracks MoE-specific metrics during training."""

    expert_utilization_history: List[float] = field(default_factory=list)
    router_aux_loss_history: List[float] = field(default_factory=list)
    router_z_loss_history: List[float] = field(default_factory=list)
    gradient_norm_history: List[float] = field(default_factory=list)
    train_loss_history: List[float] = field(default_factory=list)
    eval_loss_history: List[float] = field(default_factory=list)

    def record_step(
        self,
        step: int,
        train_loss: float,
        aux_loss: float | None = None,
        z_loss: float | None = None,
        gradient_norm: float | None = None,
        expert_utilization: float | None = None,
    ):
        """Record metrics for a training step."""
        self.train_loss_history.append(train_loss)
        if aux_loss is not None:
            self.router_aux_loss_history.append(aux_loss)
        if z_loss is not None:
            self.router_z_loss_history.append(z_loss)
        if gradient_norm is not None:
            self.gradient_norm_history.append(gradient_norm)
        if expert_utilization is not None:
            self.expert_utilization_history.append(expert_utilization)

    def record_eval(self, eval_loss: float):
        self.eval_loss_history.append(eval_loss)

    def compute_expert_utilization(self, router_probs: np.ndarray) -> float:
        """Count experts receiving meaningful traffic (healthy = 80+/129).

        Threshold scales with num_experts: 1/(2*E) catches experts that get
        at least half their fair share. For 129 experts, threshold ≈ 0.0039.
        """
        # router_probs: [batch * seq_len, num_experts]
        expert_usage = router_probs.sum(axis=0)
        expert_usage_norm = expert_usage / (expert_usage.sum() + 1e-10)
        num_experts = expert_usage_norm.shape[0]
        # Dynamic threshold: half of uniform distribution
        threshold = 1.0 / (2 * num_experts)
        active_experts = int(np.sum(expert_usage_norm > threshold))
        return float(active_experts)

    def get_summary(self) -> Dict:
        """Return summary dict for logging."""
        summary = {
            "avg_train_loss": np.mean(self.train_loss_history[-100:])
            if self.train_loss_history
            else None,
            "avg_eval_loss": np.mean(self.eval_loss_history[-10:])
            if self.eval_loss_history
            else None,
            "avg_router_aux_loss": np.mean(self.router_aux_loss_history[-100:])
            if self.router_aux_loss_history
            else None,
            "avg_router_z_loss": np.mean(self.router_z_loss_history[-100:])
            if self.router_z_loss_history
            else None,
            "current_expert_utilization": self.expert_utilization_history[-1]
            if self.expert_utilization_history
            else None,
        }
        return summary
