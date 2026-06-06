"""PEFT LoRA configuration for Gemma 4 MoE."""

import yaml
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import PreTrainedModel


def get_lora_config(config_path: str) -> LoraConfig:
    """Load LoRA config from YAML. No hardcoded values."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)["lora"]

    return LoraConfig(
        r=cfg["r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["target_modules"],
        bias=cfg.get("bias", "none"),
        task_type=cfg.get("task_type", "CAUSAL_LM"),
    )


def apply_lora(model: PreTrainedModel, config_path: str) -> PeftModel:
    """Apply LoRA to base model. Returns wrapped model with frozen base."""
    lora_cfg = get_lora_config(config_path)
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.print_trainable_parameters()
    return peft_model
