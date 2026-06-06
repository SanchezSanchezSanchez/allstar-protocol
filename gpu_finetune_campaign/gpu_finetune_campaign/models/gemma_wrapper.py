"""Gemma 4 MoE model wrapper with hardware backend switching."""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Optional
import yaml


def get_device(backend_config: dict) -> torch.device:
    """Resolve device from backend config.

    SEAM: Switch between GPU and TPU backends here.
    TPU path requires PyTorch/XLA and converted weights.
    """
    backend_type = backend_config.get("type", "gpu")

    if backend_type == "tpu":
        # SEAM: TPU Backend — requires:
        # 1. torch_xla installed
        # 2. Weights converted from PyTorch → JAX → PyTorch/XLA
        # 3. TPU v5p-8 available in GCP
        #
        # Implementation:
        #   import torch_xla.core.xla_model as xm
        #   device = xm.xla_device()
        #
        # Blocker: FlaxGemma4ForCausalLM does not exist.
        # Weight conversion must happen first (see Phase 0b in Gloria's plan).
        raise NotImplementedError(
            "TPU backend requires weight conversion from PyTorch to JAX. "
            "See Phase 0b in gloria_unified_training_plan.md. "
            "Use backend.type=gpu until conversion is complete."
        )

    # GPU Backend
    if torch.cuda.is_available():
        min_gpus = backend_config.get("gpu", {}).get("min_gpus_required", 1)
        available = torch.cuda.device_count()
        if available < min_gpus:
            raise RuntimeError(
                f"Need {min_gpus} GPUs, only {available} available. "
                f"Minimum for 26B MoE: 2×A100 80GB"
            )
        device = torch.device("cuda")
        print(f"[DEVICE] GPU backend: {available} CUDA devices available")
        return device

    # Fallback: CPU (dry-run only, will be slow)
    print("[DEVICE] No CUDA available — falling back to CPU (dry-run mode)")
    return torch.device("cpu")


def load_gemma4_model(
    config_path: str,
    backend_config: dict,
    torch_dtype: torch.dtype = torch.bfloat16,
    dry_run: bool = False,
) -> tuple:
    """Load Gemma 4 MoE model and tokenizer.

    Args:
        config_path: Path to training_config.yaml
        backend_config: Backend dict from config
        torch_dtype: Model dtype (bfloat16 for memory efficiency)
        dry_run: If True, skip actual weight loading (for testing code paths)

    Returns:
        (model, tokenizer, device)
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    model_name = cfg["model"]["name"]
    device = get_device(backend_config)

    if dry_run:
        # SEAM: Dry-run mode — return dummy model for testing code paths
        # without loading 26B weights. Use this to validate:
        # - LoRA attachment
        # - Training loop structure
        # - Data pipeline
        # - Loss computation
        print("[MODEL] Dry-run mode — using uninitialised model (no weight download)")
        # We'll create a tiny dummy model in the test harness
        return None, None, device

    # Production: load real weights
    print(f"[MODEL] Loading {model_name} in {torch_dtype}...")
    print(f"[MODEL] Backend: {backend_config.get('type', 'gpu')}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=backend_config.get("gpu", {}).get("device_map", "auto"),
        trust_remote_code=True,
    )

    print(f"[MODEL] Loaded. Parameters: {model.num_parameters():,}")
    return model, tokenizer, device


# ─── SEAM: Weight Conversion Hook ─────────────────────────────────
# PyTorch → JAX/Flax for TPU training
#
# This is the integration point for Phase 0b (Gloria's plan).
# Steps:
#   1. Load PyTorch state dict: state_dict = model.state_dict()
#   2. Extract all tensors as numpy arrays
#   3. Write Flax Gemma4MoE(nn.Module) mirroring PyTorch architecture
#   4. Map tensor names: PyTorch key → Flax param path
#   5. Verify: run same input through both, compare logits (tol < 1e-3)
#
# Implementation lives in: gpu_finetune_campaign/models/weight_conversion.py
# (not yet created — depends on weight conversion assignment)

def export_state_dict_for_conversion(
    model: nn.Module,
    output_path: str,
    format: str = "safetensors",
):
    """Export PyTorch state dict for JAX conversion.

    SEAM: This is Step 1 of Phase 0b. Exports weights in a format
    that can be loaded by the JAX/Flax model.
    """
    if format == "safetensors":
        from safetensors.torch import save_file
        save_file(model.state_dict(), output_path)
        print(f"[CONVERSION] Exported state dict to {output_path}")
    else:
        raise ValueError(f"Unsupported format: {format}")
