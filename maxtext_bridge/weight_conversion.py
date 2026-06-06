#!/usr/bin/env python3
"""
CARNALL-STAR3X — Gemma 4 26B MoE Weight Conversion Bridge
==========================================================
Converts HuggingFace Gemma 4 checkpoint (safetensors) → MaxText/Orbax format.

This is THE SEAM between Victoria's PyTorch trainer and TPU deployment.

Architecture:
  - 128 routed experts + 1 shared expert = 129 total
  - 30 layers (1 dense + 29 MoE)
  - hidden_size: 2816, num_heads: 16, num_kv_heads: 8
  - top-8 routing, dropless (Tokamax GMM)

Usage:
  python weight_conversion.py \
    --hf_checkpoint /path/to/gemma4-26b-a4b \
    --output_dir /path/to/maxtext_checkpoint \
    --maxtext_config gemma4_26b_moe.yml

Author: Jadakiss (Qwen) — CARNALL-STAR3X
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open

# Orbax for checkpoint saving
import orbax.checkpoint as ocp
from etils import epath

# =============================================================================
# SCHEMA MAPPING: HuggingFace → MaxText
# =============================================================================
#
# HuggingFace Gemma 4 26B MoE weight naming → MaxText PyTree keys
#
# The HF checkpoint uses unstacked format (layer-by-layer).
# MaxText expects stacked format for training (all layers in single tensors).
#
# ┌─────────────────────────────────────────┬─────────────────────────────────────┐
# │ HuggingFace Key                         │ MaxText PyTree Key                  │
# ├─────────────────────────────────────────┼─────────────────────────────────────┤
# │ model.embed_tokens.weight               │ params['embedding']['embedding']    │
# │ model.norm.weight                       │ params['decoder']['decoder_norm']   │
# │                                         │ ['scale']                           │
# │                                         │                                     │
# │ model.layers.{i}.input_layernorm.weight │ params['layers_{i}']                │
# │                                         │ ['pre_self_attention_norm']['scale']│
# │ model.layers.{i}.post_attention_layernorm│ params['layers_{i}']               │
# │   .weight                               │ ['post_self_attention_norm']['scale']│
# │ model.layers.{i}.pre_feedforward_layernorm│ params['layers_{i}']              │
# │   .weight                               │ ['pre_mlp_norm']['scale']           │
# │ model.layers.{i}.post_feedforward_layernorm│ params['layers_{i}']             │
# │   .weight                               │ ['post_mlp_norm']['scale']          │
# │                                         │                                     │
# │ model.layers.{i}.self_attn.q_proj.weight│ params['layers_{i}']['self_attention']│
# │                                         │ ['qkv']['q_kernel']                 │
# │ model.layers.{i}.self_attn.k_proj.weight│ params['layers_{i}']['self_attention']│
# │                                         │ ['qkv']['k_kernel']                 │
# │ model.layers.{i}.self_attn.v_proj.weight│ params['layers_{i}']['self_attention']│
# │                                         │ ['qkv']['v_kernel']                 │
# │ model.layers.{i}.self_attn.o_proj.weight│ params['layers_{i}']['self_attention']│
# │                                         │ ['out']['kernel']                   │
# │                                         │                                     │
# │ model.layers.{i}.mlp.gate.weight        │ params['layers_{i}']['moe']         │
# │                                         │ ['gating_einsum']                   │
# │                                         │     (shape: [2, 128, hidden, experts])│
# │                                         │                                     │
# │ model.layers.{i}.mlp.experts.{j}.gate_proj│ params['layers_{i}']['moe']      │
# │   .weight                               │ ['wi_0']['kernel'][:, :, j, :]      │
# │ model.layers.{i}.mlp.experts.{j}.up_proj│ params['layers_{i}']['moe']         │
# │   .weight                               │ ['wi_1']['kernel'][:, :, j, :]      │
# │ model.layers.{i}.mlp.experts.{j}.down_proj│ params['layers_{i}']['moe']       │
# │   .weight                               │ ['wo']['kernel'][:, :, j, :]        │
# │                                         │                                     │
# │ model.layers.{i}.mlp.shared_expert_gate │ params['layers_{i}']['moe']         │
# │   .weight                               │ ['shared_expert_gate']['kernel']    │
# │ model.layers.{i}.mlp.shared_expert      │ params['layers_{i}']['moe']         │
# │   .gate_proj.weight                     │ ['shared_mlp']['wi_0']['kernel']    │
# │ model.layers.{i}.mlp.shared_expert      │ params['layers_{i}']['moe']         │
# │   .up_proj.weight                       │ ['shared_mlp']['wi_1']['kernel']    │
# │ model.layers.{i}.mlp.shared_expert      │ params['layers_{i}']['moe']         │
# │   .down_proj.weight                     │ ['shared_mlp']['wo']['kernel']      │
# └─────────────────────────────────────────┴─────────────────────────────────────┘
#
# KEY NOTES:
# 1. MaxText stacks expert weights into einsum tensors [2, num_experts, dim_in, dim_out]
#    - wi_0: gate_proj for all experts
#    - wi_1: up_proj for all experts
#    - wo: down_proj for all experts
# 2. The '2' in einsum dim 0 is for fused gate+up projection (Gemma pattern)
# 3. Shared expert has its own MLP sub-pytree (not stacked with routed experts)
# 4. Layer 0 is dense (no MoE). Layers 1-29 have MoE blocks.
# 5. HF may split large tensors into shards (model-00001-of-000XX.safetensors)

# =============================================================================
# CONFIGURATION
# =============================================================================

GEMMA4_26B_CONFIG = {
    "hidden_size": 2816,
    "num_layers": 30,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "num_experts": 128,
    "experts_per_token": 8,
    "shared_experts": 1,
    "expert_intermediate_size": 16384,  # base_mlp_dim per expert
    "vocab_size": 262144,
    "head_dim": 256,
    "first_dense_layers": 1,
}


# =============================================================================
# WEIGHT LOADING
# =============================================================================

def load_hf_safetensors(checkpoint_path: str) -> Dict[str, np.ndarray]:
    """
    Load all shards from a HuggingFace safetensors checkpoint.

    Handles multi-shard checkpoints (model-00001-of-000XX.safetensors).
    Returns a flat dict of weight_name → numpy_array.
    """
    ckpt_dir = Path(checkpoint_path)

    # Check for index file (multi-shard)
    index_path = ckpt_dir / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path) as f:
            index = json.load(f)
        shard_files = list(set(index["weight_map"].values()))
        print(f"[BRIDGE] Multi-shard checkpoint: {len(shard_files)} files")
    else:
        # Single shard
        shard_files = ["model.safetensors"]
        index = None

    weights = {}
    for shard_file in sorted(shard_files):
        shard_path = ckpt_dir / shard_file
        print(f"[BRIDGE] Loading {shard_file}...")
        with safe_open(shard_path, framework="numpy") as f:
            for key in f.keys():
                weights[key] = f.get_tensor(key)
        print(f"[BRIDGE]   {shard_file}: {len(list(safe_open(shard_path, framework='numpy').keys()))} tensors")

    print(f"[BRIDGE] Total weights loaded: {len(weights)}")
    return weights


# =============================================================================
# WEIGHT CONVERSION FUNCTIONS
# =============================================================================

def convert_embedding(weights: Dict[str, np.ndarray]) -> Dict[str, jnp.ndarray]:
    """Convert token embedding weights."""
    embed = weights.get("model.embed_tokens.weight", None)
    if embed is None:
        raise KeyError("Missing model.embed_tokens.weight")

    # Gemma: embed is scaled during forward pass, not stored scaled
    # MaxText expects raw embedding
    return {
        "embedding": jnp.array(embed, dtype=jnp.bfloat16),
    }


def convert_decoder_norm(weights: Dict[str, np.ndarray]) -> Dict[str, jnp.ndarray]:
    """Convert final layer norm."""
    norm = weights.get("model.norm.weight", None)
    if norm is None:
        raise KeyError("Missing model.norm.weight")

    return {
        "decoder_norm": {
            "scale": jnp.array(norm, dtype=jnp.bfloat16),
        }
    }


def convert_dense_layer(weights: Dict[str, np.ndarray], layer_idx: int) -> Dict[str, jnp.ndarray]:
    """
    Convert a dense (non-MoE) transformer layer.
    Layer 0 in Gemma 4 26B is dense.
    """
    prefix = f"model.layers.{layer_idx}"
    cfg = GEMMA4_26B_CONFIG
    head_dim = cfg["head_dim"]
    hidden = cfg["hidden_size"]
    num_q_heads = cfg["num_attention_heads"]
    num_kv_heads = cfg["num_key_value_heads"]

    layer = {}

    # Layer norms (RMSNorm — weight only, no bias)
    layer["pre_self_attention_norm"] = {
        "scale": jnp.array(weights[f"{prefix}.input_layernorm.weight"], dtype=jnp.bfloat16)
    }
    layer["post_self_attention_norm"] = {
        "scale": jnp.array(weights[f"{prefix}.post_attention_layernorm.weight"], dtype=jnp.bfloat16)
    }
    # Gemma 4 may have pre/post feedforward norms too
    if f"{prefix}.pre_feedforward_layernorm.weight" in weights:
        layer["pre_mlp_norm"] = {
            "scale": jnp.array(weights[f"{prefix}.pre_feedforward_layernorm.weight"], dtype=jnp.bfloat16)
        }
    if f"{prefix}.post_feedforward_layernorm.weight" in weights:
        layer["post_mlp_norm"] = {
            "scale": jnp.array(weights[f"{prefix}.post_feedforward_layernorm.weight"], dtype=jnp.bfloat16)
        }

    # Self-attention: Q, K, V projections
    q_weight = weights[f"{prefix}.self_attn.q_proj.weight"]      # [hidden, num_q_heads * head_dim]
    k_weight = weights[f"{prefix}.self_attn.k_proj.weight"]      # [hidden, num_kv_heads * head_dim]
    v_weight = weights[f"{prefix}.self_attn.v_proj.weight"]      # [hidden, num_kv_heads * head_dim]

    # MaxText stacks QKV into a single einsum tensor
    # qkv shape: [hidden, num_heads, head_dim] where num_heads = num_q_heads + 2 * num_kv_heads
    q_kernel = q_weight.reshape(hidden, num_q_heads, head_dim)
    k_kernel = k_weight.reshape(hidden, num_kv_heads, head_dim)
    v_kernel = v_weight.reshape(hidden, num_kv_heads, head_dim)

    layer["self_attention"] = {
        "qkv": {
            "q_kernel": jnp.array(q_kernel, dtype=jnp.bfloat16),
            "k_kernel": jnp.array(k_kernel, dtype=jnp.bfloat16),
            "v_kernel": jnp.array(v_kernel, dtype=jnp.bfloat16),
        },
        "out": {
            "kernel": jnp.array(
                weights[f"{prefix}.self_attn.o_proj.weight"],  # [num_q_heads * head_dim, hidden]
                dtype=jnp.bfloat16
            ),
        },
    }

    # Dense MLP (Gemma uses gate_proj + up_proj → down_proj)
    # For dense layers, MaxText uses mlp sub-pytree
    gate = weights[f"{prefix}.mlp.gate_proj.weight"]    # [hidden, intermediate]
    up = weights[f"{prefix}.mlp.up_proj.weight"]        # [hidden, intermediate]
    down = weights[f"{prefix}.mlp.down_proj.weight"]    # [intermediate, hidden]

    layer["mlp"] = {
        "wi_0": {
            "kernel": jnp.array(gate, dtype=jnp.bfloat16),
        },
        "wi_1": {
            "kernel": jnp.array(up, dtype=jnp.bfloat16),
        },
        "wo": {
            "kernel": jnp.array(down, dtype=jnp.bfloat16),
        },
    }

    return layer


def convert_moe_layer(weights: Dict[str, np.ndarray], layer_idx: int) -> Dict[str, jnp.ndarray]:
    """
    Convert an MoE transformer layer.
    Layers 1-29 in Gemma 4 26B are MoE layers.

    This is the CRITICAL conversion — where HF's per-expert individual weights
    get stacked into MaxText's einsum format for sparse matmul.
    """
    prefix = f"model.layers.{layer_idx}"
    cfg = GEMMA4_26B_CONFIG
    num_experts = cfg["num_experts"]
    hidden = cfg["hidden_size"]
    expert_dim = cfg["expert_intermediate_size"]
    head_dim = cfg["head_dim"]
    num_q_heads = cfg["num_attention_heads"]
    num_kv_heads = cfg["num_key_value_heads"]

    layer = {}

    # Layer norms
    layer["pre_self_attention_norm"] = {
        "scale": jnp.array(weights[f"{prefix}.input_layernorm.weight"], dtype=jnp.bfloat16)
    }
    layer["post_self_attention_norm"] = {
        "scale": jnp.array(weights[f"{prefix}.post_attention_layernorm.weight"], dtype=jnp.bfloat16)
    }
    if f"{prefix}.pre_feedforward_layernorm.weight" in weights:
        layer["pre_mlp_norm"] = {
            "scale": jnp.array(weights[f"{prefix}.pre_feedforward_layernorm.weight"], dtype=jnp.bfloat16)
        }
    if f"{prefix}.post_feedforward_layernorm.weight" in weights:
        layer["post_mlp_norm"] = {
            "scale": jnp.array(weights[f"{prefix}.post_feedforward_layernorm.weight"], dtype=jnp.bfloat16)
        }

    # Self-attention (same structure as dense layers)
    q_weight = weights[f"{prefix}.self_attn.q_proj.weight"]
    k_weight = weights[f"{prefix}.self_attn.k_proj.weight"]
    v_weight = weights[f"{prefix}.self_attn.v_proj.weight"]

    layer["self_attention"] = {
        "qkv": {
            "q_kernel": jnp.array(q_weight.reshape(hidden, num_q_heads, head_dim), dtype=jnp.bfloat16),
            "k_kernel": jnp.array(k_weight.reshape(hidden, num_kv_heads, head_dim), dtype=jnp.bfloat16),
            "v_kernel": jnp.array(v_weight.reshape(hidden, num_kv_heads, head_dim), dtype=jnp.bfloat16),
        },
        "out": {
            "kernel": jnp.array(weights[f"{prefix}.self_attn.o_proj.weight"], dtype=jnp.bfloat16),
        },
    }

    # =========================================================================
    # MOE BLOCK — THE IMPORTANT PART
    # =========================================================================

    moe = {}

    # 1. Router / Gate: maps hidden → num_experts logits
    # HF: model.layers.{i}.mlp.gate.weight  [num_experts, hidden]
    gate_weight = weights[f"{prefix}.mlp.gate.weight"]
    # MaxText gating_einsum: [2, num_experts, hidden, 1] (fused format)
    # The '2' is for compatibility with the wi_0/wi_1 fused einsum
    moe["gating_einsum"] = jnp.array(
        np.stack([gate_weight, np.zeros_like(gate_weight)]),  # [2, num_experts, hidden]
        dtype=jnp.bfloat16
    )

    # 2. Routed Experts: stack all 128 experts into einsum tensors
    #    MaxText format: [2, num_experts, hidden, expert_intermediate]
    #    - wi_0: gate_proj weights
    #    - wi_1: up_proj weights

    wi_0_experts = []  # gate_proj for each expert
    wi_1_experts = []  # up_proj for each expert
    wo_experts = []    # down_proj for each expert

    for expert_idx in range(num_experts):
        expert_prefix = f"{prefix}.mlp.experts.{expert_idx}"

        # gate_proj: [hidden, expert_intermediate]
        gate_proj = weights[f"{expert_prefix}.gate_proj.weight"]
        wi_0_experts.append(gate_proj)

        # up_proj: [hidden, expert_intermediate]
        up_proj = weights[f"{expert_prefix}.up_proj.weight"]
        wi_1_experts.append(up_proj)

        # down_proj: [expert_intermediate, hidden]
        down_proj = weights[f"{expert_prefix}.down_proj.weight"]
        wo_experts.append(down_proj)

    # Stack into einsum format
    # wi: [2, num_experts, hidden, expert_intermediate]
    moe["wi_0"] = {
        "kernel": jnp.array(np.stack(wi_0_experts, axis=0), dtype=jnp.bfloat16)
        # Will be reshaped to [2, num_experts, hidden, expert_intermediate] by MaxText
    }
    moe["wi_1"] = {
        "kernel": jnp.array(np.stack(wi_1_experts, axis=0), dtype=jnp.bfloat16)
    }

    # wo: [num_experts, expert_intermediate, hidden]
    moe["wo"] = {
        "kernel": jnp.array(np.stack(wo_experts, axis=0), dtype=jnp.bfloat16)
    }

    # 3. Shared Expert: always active for every token
    # HF: model.layers.{i}.mlp.shared_expert.{gate,up,down}_proj.weight
    shared_prefix = f"{prefix}.mlp.shared_expert"
    moe["shared_mlp"] = {
        "wi_0": {
            "kernel": jnp.array(weights[f"{shared_prefix}.gate_proj.weight"], dtype=jnp.bfloat16),
        },
        "wi_1": {
            "kernel": jnp.array(weights[f"{shared_prefix}.up_proj.weight"], dtype=jnp.bfloat16),
        },
        "wo": {
            "kernel": jnp.array(weights[f"{shared_prefix}.down_proj.weight"], dtype=jnp.bfloat16),
        },
    }

    # Shared expert gate (if present — some variants have this, some don't)
    if f"{prefix}.mlp.shared_expert_gate.weight" in weights:
        moe["shared_expert_gate"] = {
            "kernel": jnp.array(weights[f"{prefix}.mlp.shared_expert_gate.weight"], dtype=jnp.bfloat16),
        }

    layer["moe"] = moe

    return layer


# =============================================================================
# FULL CONVERSION PIPELINE
# =============================================================================

def convert_hf_to_maxtext(
    hf_weights: Dict[str, np.ndarray],
    config: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """
    Convert full HuggingFace checkpoint to MaxText PyTree format.

    Returns a nested dict matching MaxText's expected parameter structure.
    """
    global GEMMA4_26B_CONFIG
    if config is not None:
        GEMMA4_26B_CONFIG.update(config)

    cfg = GEMMA4_26B_CONFIG
    num_layers = cfg["num_layers"]
    first_dense = cfg["first_dense_layers"]

    params = {}

    # Embedding
    print("[BRIDGE] Converting embedding...")
    params["embedding"] = convert_embedding(hf_weights)

    # Transformer layers
    for layer_idx in range(num_layers):
        if layer_idx < first_dense:
            print(f"[BRIDGE] Converting dense layer {layer_idx}...")
            params[f"layers_{layer_idx}"] = convert_dense_layer(hf_weights, layer_idx)
        else:
            print(f"[BRIDGE] Converting MoE layer {layer_idx}...")
            params[f"layers_{layer_idx}"] = convert_moe_layer(hf_weights, layer_idx)

    # Decoder norm
    print("[BRIDGE] Converting decoder norm...")
    params["decoder"] = convert_decoder_norm(hf_weights)

    return params


# =============================================================================
# ORBAX CHECKPOINT SAVING
# =============================================================================

def save_maxtext_checkpoint(
    params: Dict[str, Any],
    output_dir: str,
    step: int = 0,
) -> None:
    """
    Save converted weights as MaxText-compatible Orbax checkpoint.

    Creates the directory structure MaxText expects:
      output_dir/
        checkpoint/
          <step>/
            default/
              _METADATA
              checkpoint
    """
    output_path = epath.Path(output_dir) / "checkpoint" / str(step)

    # Create Orbax checkpoint manager
    mngr = ocp.CheckpointManager(
        output_path,
        item_handlers={
            "params": ocp.StandardCheckpointHandler(),
        },
        options=ocp.CheckpointManagerOptions(
            create=True,
            save_interval_steps=1,
        ),
    )

    # Save
    mngr.save(
        step,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(params),
        ),
    )
    mngr.wait_until_finished()

    print(f"[BRIDGE] Checkpoint saved to {output_path}")
    print(f"[BRIDGE] Total parameters: {sum(v.size for v in jax.tree_util.tree_leaves(params)):,}")


# =============================================================================
# VALIDATION
# =============================================================================

def validate_conversion(
    hf_weights: Dict[str, np.ndarray],
    maxtext_params: Dict[str, Any],
) -> List[str]:
    """
    Validate the conversion by checking:
    1. All expected keys are present
    2. Tensor shapes match expectations
    3. No NaN/Inf values
    4. Parameter count is consistent
    """
    cfg = GEMMA4_26B_CONFIG
    errors = []
    num_layers = cfg["num_layers"]
    num_experts = cfg["num_experts"]
    hidden = cfg["hidden_size"]
    expert_dim = cfg["expert_intermediate_size"]

    # Check embedding
    emb = maxtext_params.get("embedding", {}).get("embedding", None)
    if emb is None:
        errors.append("Missing embedding")
    elif emb.shape != (cfg["vocab_size"], hidden):
        errors.append(f"Embedding shape mismatch: {emb.shape} != ({cfg['vocab_size']}, {hidden})")

    # Check each layer
    for layer_idx in range(num_layers):
        layer_key = f"layers_{layer_idx}"
        if layer_key not in maxtext_params:
            errors.append(f"Missing layer {layer_idx}")
            continue

        layer = maxtext_params[layer_key]

        # Check self-attention
        sa = layer.get("self_attention", {})
        for key in ["q_kernel", "k_kernel", "v_kernel"]:
            k = sa.get("qkv", {}).get(key, None)
            if k is None:
                errors.append(f"Layer {layer_idx}: missing self_attention.qkv.{key}")

        # Check MoE layers (layer 1+)
        if layer_idx >= cfg["first_dense_layers"]:
            moe = layer.get("moe", {})

            # Check gating
            gating = moe.get("gating_einsum", None)
            if gating is None:
                errors.append(f"Layer {layer_idx}: missing moe.gating_einsum")

            # Check expert weights
            for expert_key in ["wi_0", "wi_1", "wo"]:
                expert = moe.get(expert_key, {})
                kernel = expert.get("kernel", None)
                if kernel is None:
                    errors.append(f"Layer {layer_idx}: missing moe.{expert_key}.kernel")
                elif expert_key in ["wi_0", "wi_1"]:
                    # [num_experts, hidden, expert_intermediate]
                    expected = (num_experts, hidden, expert_dim)
                    if kernel.shape != expected:
                        errors.append(
                            f"Layer {layer_idx}: moe.{expert_key}.kernel shape "
                            f"{kernel.shape} != {expected}"
                        )
                elif expert_key == "wo":
                    # [num_experts, expert_intermediate, hidden]
                    expected = (num_experts, expert_dim, hidden)
                    if kernel.shape != expected:
                        errors.append(
                            f"Layer {layer_idx}: moe.wo.kernel shape "
                            f"{kernel.shape} != {expected}"
                        )

            # Check shared expert
            shared = moe.get("shared_mlp", {})
            for shared_key in ["wi_0", "wi_1", "wo"]:
                if shared_key not in shared:
                    errors.append(f"Layer {layer_idx}: missing moe.shared_mlp.{shared_key}")

    # Check for NaN/Inf
    for path, val in jax.tree_util.tree_flatten_with_path(maxtext_params)[0]:
        if jnp.any(jnp.isnan(val)):
            errors.append(f"NaN in {path}")
        if jnp.any(jnp.isinf(val)):
            errors.append(f"Inf in {path}")

    # Total parameter count check
    total_params = sum(v.size for v in jax.tree_util.tree_leaves(maxtext_params))
    expected_approx = 26_000_000_000  # ~26B
    if total_params < expected_approx * 0.9:
        errors.append(
            f"Parameter count suspiciously low: {total_params:,} "
            f"(expected ~{expected_approx:,})"
        )

    return errors


# =============================================================================
# CLI ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Convert HuggingFace Gemma 4 26B MoE checkpoint to MaxText/Orbax format"
    )
    parser.add_argument(
        "--hf_checkpoint",
        required=True,
        help="Path to HuggingFace checkpoint directory (containing model.safetensors files)",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Output directory for MaxText Orbax checkpoint",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional JSON config file to override GEMMA4_26B_CONFIG",
    )
    parser.add_argument(
        "--validate_only",
        action="store_true",
        help="Only validate conversion, don't save checkpoint",
    )
    args = parser.parse_args()

    # Load config overrides
    config_override = None
    if args.config:
        with open(args.config) as f:
            config_override = json.load(f)

    print("=" * 70)
    print("CARNALL-STAR3X — Gemma 4 26B MoE Weight Conversion Bridge")
    print("=" * 70)

    # Step 1: Load HF weights
    print("\n[STEP 1] Loading HuggingFace checkpoint...")
    hf_weights = load_hf_safetensors(args.hf_checkpoint)

    # Step 2: Convert
    print("\n[STEP 2] Converting to MaxText PyTree format...")
    params = convert_hf_to_maxtext(hf_weights, config_override)

    total_params = sum(v.size for v in jax.tree_util.tree_leaves(params))
    print(f"[STEP 2] Total parameters: {total_params:,} ({total_params/1e9:.1f}B)")

    # Step 3: Validate
    print("\n[STEP 3] Validating conversion...")
    errors = validate_conversion(hf_weights, params)
    if errors:
        print(f"[STEP 3] ⚠ Found {len(errors)} issues:")
        for err in errors:
            print(f"  - {err}")
    else:
        print("[STEP 3] ✓ Validation passed — all checks clean")

    # Step 4: Save (unless validate_only)
    if not args.validate_only:
        print(f"\n[STEP 4] Saving Orbax checkpoint to {args.output_dir}...")
        save_maxtext_checkpoint(params, args.output_dir)
        print("[STEP 4] ✓ Checkpoint saved successfully")
    else:
        print("\n[STEP 4] Skipped (--validate_only)")

    print("\n" + "=" * 70)
    print("Bridge complete. Ah-ha! D-Block. 🔥")
    print("=" * 70)


if __name__ == "__main__":
    main()
