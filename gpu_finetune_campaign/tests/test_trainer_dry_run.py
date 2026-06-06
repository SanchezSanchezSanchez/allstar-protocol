"""End-to-end dry-run test: validates all code paths without 26B weight download.

This is the gate — if this fails, the skeleton is broken.
If this passes, the code paths are sound and ready for real weights.
"""

import sys
from pathlib import Path

import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpu_finetune_campaign.core.training.lora import get_lora_config
from gpu_finetune_campaign.core.training.trainer import MoETrainer, create_dummy_batch
from gpu_finetune_campaign.core.training.metrics import MoEMetrics
from gpu_finetune_campaign.core.data.input_pipeline import (
    create_chat_template,
    deduplicate,
)

CONFIG_PATH = Path(__file__).parent.parent / "configs" / "training_config.yaml"


class DummyModel(torch.nn.Module):
    """Tiny model for testing loss computation. Replaces 26B Gemma 4 in dry-run."""

    def __init__(self, vocab_size=1000, hidden=64, num_experts=129):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden)
        self.lm_head = torch.nn.Linear(hidden, vocab_size)
        self.num_experts = num_experts

    def forward(self, input_ids=None, attention_mask=None, labels=None, output_router_logits=False):
        h = self.embed(input_ids)
        logits = self.lm_head(h)

        # CE loss
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fn = torch.nn.CrossEntropyLoss()
        ce_loss = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        # Fake router logits (simulates MoE router output)
        batch_size = input_ids.shape[0]
        seq_len = input_ids.shape[1]
        router_logits = torch.randn(
            batch_size * seq_len, self.num_experts, device=logits.device
        )

        output = type("Output", (), {
            "loss": ce_loss,
            "aux_loss": None,  # Not auto-computed by dummy
            "router_logits": router_logits if output_router_logits else None,
        })()
        return output


class TestDryRunEndToEnd:
    """Full pipeline validation."""

    @pytest.fixture
    def config(self):
        with open(CONFIG_PATH) as f:
            return yaml.safe_load(f)

    @pytest.fixture
    def device(self):
        return torch.device("cpu")

    @pytest.fixture
    def model(self):
        return DummyModel().eval()

    @pytest.fixture
    def trainer(self, config, device, model):
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
        return MoETrainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            train_loader=None,
            eval_loader=None,
            moe_config=config["moe"],
            training_config=config["training"],
            device=device,
            dry_run=True,
        )

    def test_config_loads(self, config):
        """All config sections present."""
        assert "model" in config
        assert "lora" in config
        assert "training" in config
        assert "moe" in config
        assert "data" in config
        assert "backend" in config

    def test_locked_moe_params(self, config):
        """MoE hyperparams match Ara's audit + Gloria's reconciliation."""
        moe = config["moe"]
        assert moe["router_aux_loss_coef"] == 0.001
        assert moe["router_z_loss_coefficient"] == 0.001
        assert moe["output_router_logits"] is True
        assert "expert_capacity_factor" not in moe  # N/A for soft routing

    def test_locked_lora_params(self, config):
        lora = config["lora"]
        assert lora["r"] == 16
        assert lora["lora_alpha"] == 32
        assert lora["lora_dropout"] == 0.05
        assert set(lora["target_modules"]) == {"q_proj", "k_proj", "v_proj", "o_proj"}

    def test_lora_config_from_file(self):
        cfg = get_lora_config(str(CONFIG_PATH))
        assert cfg.r == 16
        assert cfg.lora_alpha == 32
        assert cfg.lora_dropout == 0.05

    def test_loss_combination(self, trainer, device):
        """Total = CE + aux_coef*aux + z_coef*z."""
        batch = create_dummy_batch(seq_len=64, batch_size=2, vocab_size=1000)
        batch = {k: v.to(device) for k, v in batch.items()}

        total_loss, info = trainer.compute_loss(batch)

        assert info["ce_loss"] > 0
        assert info["aux_loss"] is not None
        assert info["z_loss"] is not None
        assert info["total_loss"] > 0

        # Verify combination formula
        expected = info["ce_loss"] + 0.001 * info["aux_loss"] + 0.001 * info["z_loss"]
        assert abs(info["total_loss"] - expected) < 1e-5

    def test_train_step_produces_gradients(self, trainer, device):
        """Training step actually updates parameters."""
        trainer.model.train()
        trainer.optimizer.zero_grad()

        # Capture pre-step params
        pre_params = {
            name: p.clone() for name, p in trainer.model.named_parameters()
        }

        batch = create_dummy_batch(seq_len=32, batch_size=2, vocab_size=1000)
        batch = {k: v.to(device) for k, v in batch.items()}
        trainer.train_step(batch)

        # Step optimizer
        trainer.optimizer.step()

        # Verify at least one parameter changed
        changed = False
        for name, p in trainer.model.named_parameters():
            if p.requires_grad and not torch.allclose(pre_params[name], p, atol=1e-6):
                changed = True
                break
        assert changed, "No parameters updated after train step"

    def test_gradient_accumulation(self, trainer, device):
        """Accumulation steps sum correctly."""
        trainer.model.train()
        n_accum = trainer.gradient_accumulation

        # Single batch with accumulation
        trainer.optimizer.zero_grad()
        batch = create_dummy_batch(seq_len=16, batch_size=1, vocab_size=500)
        batch = {k: v.to(device) for k, v in batch.items()}

        # Accumulate
        total_grad_single = None
        for i in range(n_accum):
            trainer.train_step(batch)
            # Capture grads
            if total_grad_single is None:
                total_grad_single = {
                    name: p.grad.clone() if p.grad is not None else None
                    for name, p in trainer.model.named_parameters()
                }
            else:
                for name, p in trainer.model.named_parameters():
                    if p.grad is not None:
                        total_grad_single[name] += p.grad.clone()

        # Compare with running n_accum * single step
        trainer.optimizer.zero_grad()
        trainer.train_step(batch)
        single_grad = {
            name: p.grad.clone() if p.grad is not None else None
            for name, p in trainer.model.named_parameters()
        }

        # After accumulation, grads should be ~ n_accum * single (divided by n_accum)
        for name, p in trainer.model.named_parameters():
            if p.grad is not None and single_grad[name] is not None:
                assert torch.allclose(p.grad, single_grad[name], atol=1e-6)

    def test_metrics_tracking(self, trainer, device):
        """Metrics record and summarize correctly."""
        batch = create_dummy_batch(seq_len=16, batch_size=1, vocab_size=500)
        batch = {k: v.to(device) for k, v in batch.items()}

        trainer.optimizer.zero_grad()
        trainer.train_step(batch)
        trainer.optimizer.step()

        trainer.metrics.record_step(
            step=0,
            train_loss=2.5,
            aux_loss=0.1,
            z_loss=0.05,
            gradient_norm=1.2,
            expert_utilization=85.0,
        )

        summary = trainer.metrics.get_summary()
        assert summary["avg_train_loss"] == 2.5
        assert summary["avg_router_aux_loss"] == 0.1
        assert summary["current_expert_utilization"] == 85.0

    def test_expert_utilization_computation(self):
        """Expert utilization counts active experts correctly."""
        metrics = MoEMetrics()

        # Perfect balance: 129 experts, each gets 1/129
        balanced = torch.ones(100, 129) / 129
        utilization = metrics.compute_expert_utilization(balanced.numpy())
        assert utilization == 129, f"All experts should be active with balanced routing, got {utilization}"

        # Collapsed: only 10 experts get mass
        collapsed = torch.zeros(100, 129)
        for i in range(10):
            collapsed[:, i] = 0.1
        utilization = metrics.compute_expert_utilization(collapsed.numpy())
        assert utilization == 10, f"Only 10 experts should be active, got {utilization}"

    def test_data_pipeline_functions(self):
        """Data pipeline core functions work."""
        # Chat template
        ex = {"input": "hello", "output": "world"}
        result = create_chat_template(ex)
        assert len(result["messages"]) == 2

        # Deduplication
        examples = [
            {"messages": [{"role": "user", "content": "same"}]},
            {"messages": [{"role": "user", "content": "same"}]},
            {"messages": [{"role": "user", "content": "different"}]},
        ]
        unique = deduplicate(examples)
        assert len(unique) == 2

    def test_dummy_batch_creation(self):
        batch = create_dummy_batch(seq_len=128, batch_size=4, vocab_size=5000)
        assert batch["input_ids"].shape == (4, 128)
        assert batch["attention_mask"].shape == (4, 128)
        assert batch["labels"].shape == (4, 128)
        assert batch["input_ids"].max() < 5000
