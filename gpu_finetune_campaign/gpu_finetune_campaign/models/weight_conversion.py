"""PyTorch ↔ JAX/Flax weight conversion for MaxText integration.

SEAM: This module is the bridge between PyTorch training (GPU) and
MaxText/JAX training (TPU). It handles:
  1. Export PyTorch state dict → numpy arrays (safetensors)
  2. Map PyTorch tensor names → Flax/MaxText param paths
  3. Verify converted weights match (logit diff < 1e-3)
  4. Load converted weights into Flax model for MaxText training

Phase 0b in gloria_unified_training_plan.md.
"""

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors


# ─── Tensor Name Mapping: PyTorch → Flax/MaxText ────────────────────
# Gemma 4 MoE architecture tensor name correspondence.
# These mappings must match both HuggingFace and MaxText naming conventions.

PYTORCH_TO_FLAX_MAP: Dict[str, str] = {
    # Embedding
    "model.embed_tokens.weight": "embedder.input_emb",
    # Per-layer norms
    "model.norm.weight": "final_norm.scale",
    # LM head
    "lm_head.weight": "lm_head.kernel",
    # Pattern for transformer layers:
    # model.layers.{i}.XXX → transformer.layer_{i}.XXX
}

# MoE-specific mappings (Gemma 4 26B A4B: 128 experts + 1 shared)
MOE_TENSOR_PATTERNS = {
    # Shared expert (dense MLP)
    "model.layers.{layer}.mlp.shared_expert.gate_proj.weight":
        "transformer.layer_{layer}.mlp.shared_expert.gate.kernel",
    "model.layers.{layer}.mlp.shared_expert.up_proj.weight":
        "transformer.layer_{layer}.mlp.shared_expert.up.kernel",
    "model.layers.{layer}.mlp.shared_expert.down_proj.weight":
        "transformer.layer_{layer}.mlp.shared_expert.down.kernel",

    # Router
    "model.layers.{layer}.mlp.gate.weight":
        "transformer.layer_{layer}.mlp.router.kernel",
    "model.layers.{layer}.mlp.gate.bias":
        "transformer.layer_{layer}.mlp.router.bias",

    # Per-expert weights (sparse — only stored for active experts)
    # Note: HF stores all 128, but MaxText may shard differently
    "model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight":
        "transformer.layer_{layer}.mlp.experts.{expert}.gate.kernel",
    "model.layers.{layer}.mlp.experts.{expert}.up_proj.weight":
        "transformer.layer_{layer}.mlp.experts.{expert}.up.kernel",
    "model.layers.{layer}.mlp.experts.{expert}.down_proj.weight":
        "transformer.layer_{layer}.mlp.experts.{expert}.down.kernel",

    # Attention (standard — not MoE-specific)
    "model.layers.{layer}.self_attn.q_proj.weight":
        "transformer.layer_{layer}.attention.query.kernel",
    "model.layers.{layer}.self_attn.k_proj.weight":
        "transformer.layer_{layer}.attention.key.kernel",
    "model.layers.{layer}.self_attn.v_proj.weight":
        "transformer.layer_{layer}.attention.value.kernel",
    "model.layers.{layer}.self_attn.o_proj.weight":
        "transformer.layer_{layer}.attention.out.kernel",

    # Layer norms
    "model.layers.{layer}.input_layernorm.weight":
        "transformer.layer_{layer}.pre_attention_norm.scale",
    "model.layers.{layer}.post_attention_layernorm.weight":
        "transformer.layer_{layer}.post_attention_norm.scale",
    "model.layers.{layer}.post_feedforward_layernorm.weight":
        "transformer.layer_{layer}.post_ffn_norm.scale",
}


import re


def map_tensor_name(pt_name: str) -> Optional[str]:
    """Map a PyTorch state dict key to Flax/MaxText param path.

    Handles:
    - Direct mappings (embedding, final norm, lm_head)
    - Pattern mappings with layer/expert index substitution
    - LoRA adapter tensors (prefixed with lora_)

    Returns None if no mapping found.
    """
    # Direct match
    if pt_name in PYTORCH_TO_FLAX_MAP:
        return PYTORCH_TO_FLAX_MAP[pt_name]

    # LoRA tensors — keep as-is with lora_ prefix
    if "lora_" in pt_name:
        return pt_name

    # Pattern matching for transformer layers
    # Use regex for precise matching instead of string prefix hacks
    for pattern, template in MOE_TENSOR_PATTERNS.items():
        # Convert {layer}/{expert} placeholders to regex
        regex_pattern = re.escape(pattern)
        regex_pattern = regex_pattern.replace(r"\{layer\}", r"(\d+)")
        regex_pattern = regex_pattern.replace(r"\{expert\}", r"(\d+)")
        regex_pattern = "^" + regex_pattern + "$"

        match = re.match(regex_pattern, pt_name)
        if match:
            groups = match.groups()
            # groups = (layer_num, expert_num) or just (layer_num)
            layer_num = groups[0]
            if len(groups) > 1:
                expert_num = groups[1]
                return template.format(layer=layer_num, expert=expert_num)
            else:
                return template.format(layer=layer_num)

    return None


def export_for_conversion(
    model: nn.Module,
    output_path: str,
    include_lora: bool = True,
) -> Dict[str, str]:
    """Export PyTorch state dict for JAX/Flax conversion.

    Saves weights in safetensors format with a sidecar JSON mapping file.

    Args:
        model: PyTorch model (with or without LoRA)
        output_path: Output .safetensors path
        include_lora: Whether to include LoRA adapter weights

    Returns:
        Mapping dict: {pytorch_key: flax_key}
    """
    state_dict = model.state_dict()

    # Filter LoRA if needed
    if not include_lora:
        state_dict = {k: v for k, v in state_dict.items() if "lora_" not in k}

    # Convert to float32 for deterministic conversion
    state_dict_fp32 = {
        k: v.detach().cpu().float() for k, v in state_dict.items()
    }

    # Save safetensors
    save_safetensors(state_dict_fp32, output_path)

    # Build mapping
    mapping = {}
    unmapped = []
    for pt_key in state_dict_fp32:
        flax_key = map_tensor_name(pt_key)
        if flax_key is not None:
            mapping[pt_key] = flax_key
        else:
            unmapped.append(pt_key)

    # Save mapping as sidecar JSON
    mapping_path = output_path.replace(".safetensors", "_mapping.json")
    with open(mapping_path, "w") as f:
        json.dump({
            "mapping": mapping,
            "unmapped": unmapped,
            "total_tensors": len(state_dict_fp32),
            "mapped_tensors": len(mapping),
            "unmapped_tensors": len(unmapped),
        }, f, indent=2)

    print(f"[CONVERSION] Exported {len(state_dict_fp32)} tensors to {output_path}")
    print(f"[CONVERSION] Mapped: {len(mapping)}, Unmapped: {len(unmapped)}")
    if unmapped:
        print(f"[CONVERSION] Unmapped keys (first 10): {unmapped[:10]}")

    return mapping


def load_converted_weights(
    safetensors_path: str,
    mapping_path: str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Load previously exported weights for JAX/Flax use.

    Args:
        safetensors_path: Path to .safetensors file
        mapping_path: Path to *_mapping.json sidecar

    Returns:
        (flax_state_dict, pytorch_to_flax_mapping)
    """
    # Load mapping
    with open(mapping_path) as f:
        mapping_data = json.load(f)
    mapping = mapping_data["mapping"]

    # Load safetensors
    flax_state = {}
    with safe_open(safetensors_path, framework="np") as f:
        for pt_key in f.keys():
            arr = f.get_tensor(pt_key)
            # Transpose 2D weights if needed (PyTorch → JAX convention)
            # Most linear layers: PyTorch [out, in] → JAX [in, out]
            if arr.ndim == 2 and pt_key in mapping:
                arr = arr.T
            flax_state[pt_key] = arr

    return flax_state, mapping


def verify_conversion(
    pt_model: nn.Module,
    flax_model=None,
    flax_params=None,
    sample_input: torch.Tensor = None,
    atol: float = 1e-3,
) -> Dict:
    """Verify PyTorch and Flax models produce matching outputs.

    Runs the same input through both models and compares logits.
    This is the gate — if this fails, the conversion is wrong.

    CONTRACT GATE: max logit diff must be < atol (default 1e-3).

    Args:
        pt_model: PyTorch model (eval mode)
        flax_model: FlaxGemma4ForCausalLM instance (optional, loaded if None)
        flax_params: Converted Flax param tree (required if flax_model provided)
        sample_input: Input tensor [batch, seq_len]
        atol: Absolute tolerance for logit comparison

    Returns:
        Verification report dict
    """
    import numpy as np

    pt_model.eval()
    input_ids = sample_input.detach().cpu().numpy()

    with torch.no_grad():
        pt_output = pt_model(sample_input, output_hidden_states=False)
        pt_logits = pt_output.logits.detach().cpu().numpy()

    # Flax forward pass — requires Flax model class + params
    if flax_model is None or flax_params is None:
        report = {
            "pt_logits_shape": pt_logits.shape,
            "flax_logits_shape": None,
            "max_diff": None,
            "mean_diff": None,
            "passed": False,
            "atol": atol,
            "note": "Flax model class and params required for logit comparison",
        }
        print(f"[VERIFY] PyTorch logits shape: {pt_logits.shape}")
        print(f"[VERIFY] Flax comparison pending — provide flax_model + flax_params")
        return report

    import jax

    input_ids_jax = jax.numpy.array(input_ids)
    flax_logits = flax_model.apply(flax_params, input_ids_jax)
    flax_logits_np = np.array(flax_logits)

    # Compare
    max_diff = float(np.max(np.abs(pt_logits - flax_logits_np)))
    mean_diff = float(np.mean(np.abs(pt_logits - flax_logits_np)))
    passed = max_diff < atol

    report = {
        "pt_logits_shape": pt_logits.shape,
        "flax_logits_shape": flax_logits_np.shape,
        "max_diff": max_diff,
        "mean_diff": mean_diff,
        "atol": atol,
        "passed": passed,
        "note": "PASSED" if passed else f"FAILED — max diff {max_diff:.6f} >= {atol}",
    }

    print(f"\n[VERIFY] PyTorch logits: {pt_logits.shape}")
    print(f"[VERIFY] Flax logits:    {flax_logits_np.shape}")
    print(f"[VERIFY] Max diff:  {max_diff:.8f}")
    print(f"[VERIFY] Mean diff: {mean_diff:.8f}")
    print(f"[VERIFY] Gate: max diff < {atol} → {'PASSED ✓' if passed else 'FAILED ✗'}")

    return report


# ─── SEAM: MaxText Weight Format ──────────────────────────────────
# MaxText uses Orbax checkpoint format, not raw Flax params.
# After Flax conversion, weights must be saved as Orbax checkpoints:
#
#   import orbax.checkpoint as ocp
#   checkpointer = ocp.PyTreeCheckpointer()
#   checkpointer.save(save_dir, pytree=flax_params)
#
# The MaxText config then loads this checkpoint during training.
# See: google/maxtext/checkpointing.md

def export_for_maxtext(
    flax_params: dict,
    output_dir: str,
):
    """Export Flax params as Orbax checkpoint for MaxText.

    SEAM: This is the final step before MaxText training.
    MaxText reads Orbax checkpoints natively via load_parameters_path.

    Args:
        flax_params: Nested dict of Flax/MaxText param paths → numpy arrays
        output_dir: Directory to save Orbax checkpoint

    Returns:
        Path to the saved Orbax checkpoint directory
    """
    import orbax.checkpoint as ocp
    import jax

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Convert numpy arrays to JAX arrays for proper Orbax serialization
    jax_params = jax.tree_util.tree_map(jax.numpy.array, flax_params)

    # Save as Orbax checkpoint
    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_dir = str(output_path / "orbax_checkpoint")
    checkpointer.save(checkpoint_dir, pytree=jax_params)

    # Save metadata for traceability
    metadata = {
        "total_params": len(jax.tree_util.tree_leaves(jax_params)),
        "total_bytes": sum(
            arr.nbytes for arr in jax.tree_util.tree_leaves(jax_params)
        ),
        "param_keys": list(jax.tree_util.tree_structure(jax_params)),
    }
    with open(output_path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[MAXTEXT] Orbax checkpoint saved to: {checkpoint_dir}")
    print(f"[MAXTEXT] Total params: {metadata['total_params']}")
    print(f"[MAXTEXT] Total size: {metadata['total_bytes'] / 1e9:.2f} GB")
    print(f"[MAXTEXT] MaxText config: set load_parameters_path to {output_dir}")

    return checkpoint_dir
