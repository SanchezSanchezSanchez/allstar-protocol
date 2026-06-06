"""Tests for LoRA configuration loading."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpu_finetune_campaign.core.training.lora import get_lora_config


CONFIG_PATH = Path(__file__).parent.parent / "configs" / "training_config.yaml"


class TestLoRAConfig:
    def test_config_loads(self):
        cfg = get_lora_config(str(CONFIG_PATH))
        assert cfg is not None

    def test_locked_hyperparams(self):
        """Verify locked values from 4/4 consensus."""
        cfg = get_lora_config(str(CONFIG_PATH))
        assert cfg.r == 16, "LoRA rank must be 16 (locked D1)"
        assert cfg.lora_alpha == 32, "LoRA alpha must be 32 (2x ratio)"
        assert cfg.lora_dropout == 0.05, "LoRA dropout must be 0.05"

    def test_target_modules(self):
        """Attention-only LoRA targets."""
        cfg = get_lora_config(str(CONFIG_PATH))
        expected = ["q_proj", "k_proj", "v_proj", "o_proj"]
        assert set(cfg.target_modules) == set(expected)

    def test_no_gate_modules_by_default(self):
        """Gate LoRA is Phase 2 only."""
        cfg = get_lora_config(str(CONFIG_PATH))
        # gate_proj should not be in target modules
        assert "gate_proj" not in cfg.target_modules

    def test_task_type(self):
        cfg = get_lora_config(str(CONFIG_PATH))
        assert cfg.task_type == "CAUSAL_LM"

    def test_bias_none(self):
        cfg = get_lora_config(str(CONFIG_PATH))
        assert cfg.bias == "none"
