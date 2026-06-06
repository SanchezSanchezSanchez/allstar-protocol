#!/usr/bin/env python3
"""
CARNALL-STAR3X — Checkpoint Conversion Runner
================================================
Converts Victoria's PyTorch checkpoint (safetensors + mapping.json)
to MaxText-compatible Orbax checkpoint format.

This is THE SEAM: Victoria (PyTorch export) → Qwen (Orbax/MaxText)

Contract:
  Input:  checkpoints/gemma4-moe-lora/checkpoint-{N}/
            ├── model.safetensors       (FP32, all tensors)
            └── model_mapping.json      (PyTorch → Flax name mapping)

  Output: gs://.../converted_weights/{run}/
            └── orbax_checkpoint/
                └── checkpoint          (Orbax PyTree)

Transposition rule:
  - 2D weights: PyTorch [out, in] → JAX [in, out]  → .T
  - Embeddings: NOT transposed (lookup table)
  - Layer norms: NOT transposed (1D arrays)

Usage:
  python convert_checkpoint.py \
    --checkpoint checkpoints/gemma4-moe-lora/checkpoint-500 \
    --output converted_weights/gemma4-moe-lora-alpha
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open

import orbax.checkpoint as ocp
from etils import epath


# ─── KNOWN 2D WEIGHT PATTERNS (need transpose) ────────────────────────
# These are the tensor types that are matrix-multiplied, not looked up.
# Embedding and LayerNorm are the exceptions (no transpose).

NEEDS_TRANSPOSE_PATTERNS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "mlp.gate",          # router gate
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
    "mlp.shared_expert_gate",
    "lm_head",
]

NEVER_TRANSPOSE_PATTERNS = [
    "embed_tokens",      # embedding lookup
    "norm.weight",       # layer norm (1D)
    "layernorm",         # layer norm variant
    "lora_",             # LoRA passthrough
]


def should_transpose(tensor_name: str, shape: tuple) -> bool:
    """
    Determine if a tensor needs transposition based on its name and shape.

    Rule: 2D weights that are matrix-multiplied get transposed.
    Exceptions: embeddings (lookup), layer norms (1D), LoRA (passthrough).
    """
    # Only 2D tensors get transposed
    if len(shape) != 2:
        return False

    # Check never-transpose patterns first
    for pattern in NEVER_TRANSPOSE_PATTERNS:
        if pattern in tensor_name:
            return False

    # Check needs-transpose patterns
    for pattern in NEEDS_TRANSPOSE_PATTERNS:
        if pattern in tensor_name:
            return True

    # Default: if 2D and not explicitly excluded, transpose
    # (safer to transpose linear weights than not)
    return True


def load_checkpoint(checkpoint_dir: str) -> tuple:
    """
    Load a Victoria-format checkpoint.

    Returns:
        (tensors_dict, mapping_dict)
        tensors_dict: {pytorch_name: numpy_array}
        mapping_dict: {"mapping": {pytorch_name: flax_name}, ...}
    """
    ckpt_path = Path(checkpoint_dir)

    # Load safetensors
    safetensors_path = ckpt_path / "model.safetensors"
    if not safetensors_path.exists():
        raise FileNotFoundError(f"Missing model.safetensors at {ckpt_path}")

    print(f"[CONVERT] Loading safetensors from {safetensors_path}...")
    tensors = {}
    with safe_open(safetensors_path, framework="numpy") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)

    print(f"[CONVERT] Loaded {len(tensors)} tensors")

    # Load mapping
    mapping_path = ckpt_path / "model_mapping.json"
    if not mapping_path.exists():
        raise FileNotFoundError(f"Missing model_mapping.json at {ckpt_path}")

    with open(mapping_path) as f:
        mapping_data = json.load(f)

    mapping = mapping_data.get("mapping", {})
    print(f"[CONVERT] Loaded mapping: {len(mapping)} entries")

    return tensors, mapping_data


def convert_tensors(
    tensors: Dict[str, np.ndarray],
    mapping: Dict[str, str],
    unmapped: Optional[list] = None,
) -> Dict[str, jnp.ndarray]:
    """
    Convert PyTorch tensors to Flax/JAX format using the mapping.

    Applies transposition where needed per the contract:
      - 2D weights: .T (PyTorch [out,in] → JAX [in,out])
      - Embeddings: no transpose
      - Layer norms: no transpose (1D)

    Returns:
        {flax_name: jnp_array}
    """
    flax_params = {}
    transpose_count = 0
    no_transpose_count = 0

    for pt_key, flax_key in mapping.items():
        if pt_key not in tensors:
            print(f"[CONVERT] ⚠ WARNING: {pt_key} in mapping but not in tensors — skipping")
            continue

        arr = tensors[pt_key]
        needs_t = should_transpose(pt_key, arr.shape)

        if needs_t:
            arr = arr.T
            transpose_count += 1

        flax_params[flax_key] = jnp.array(arr, dtype=jnp.bfloat16)
        if not needs_t:
            no_transpose_count += 1

    print(f"[CONVERT] Converted {len(flax_params)} tensors")
    print(f"[CONVERT]   Transposed: {transpose_count}")
    print(f"[CONVERT]   No transpose: {no_transpose_count}")

    # Report unmapped if provided
    if unmapped:
        print(f"[CONVERT]   Unmapped tensors (skipped): {len(unmapped)}")
        for name in unmapped[:10]:
            print(f"      - {name}")
        if len(unmapped) > 10:
            print(f"      ... and {len(unmapped) - 10} more")

    return flax_params


def save_orbax_checkpoint(
    params: Dict[str, jnp.ndarray],
    output_dir: str,
    step: int = 0,
) -> str:
    """
    Save Flax params as Orbax checkpoint.

    Creates MaxText-compatible directory structure.

    Returns:
        Path to saved checkpoint
    """
    output_path = epath.Path(output_dir) / "checkpoint" / str(step)

    print(f"[CONVERT] Saving Orbax checkpoint to {output_path}...")

    checkpointer = ocp.PyTreeCheckpointer()
    # save takes the pytree as the first positional arg after directory
    checkpointer.save(str(output_path), params, force=True)

    total_params = sum(v.size for v in jax.tree_util.tree_leaves(params))
    print(f"[CONVERT] ✓ Checkpoint saved")
    print(f"[CONVERT]   Total parameters: {total_params:,}")
    print(f"[CONVERT]   Path: {output_path}")

    return str(output_path)


def verify_checkpoint(
    original_tensors: Dict[str, np.ndarray],
    flax_params: Dict[str, jnp.ndarray],
    mapping: Dict[str, str],
) -> list:
    """
    Verify the conversion by checking:
    1. All mapped tensors are present in Flax params
    2. Tensor shapes are consistent (after transpose)
    3. No NaN/Inf values
    4. Values match (accounting for bfloat16 quantization)

    Returns:
        List of error strings (empty = clean)
    """
    errors = []

    for pt_key, flax_key in mapping.items():
        if pt_key not in original_tensors:
            continue  # Already warned during conversion

        if flax_key not in flax_params:
            errors.append(f"Missing Flax param: {flax_key} (from {pt_key})")
            continue

        orig = original_tensors[pt_key]
        converted = np.array(flax_params[flax_key])

        # Shape check (accounting for transpose)
        expected_shape = orig.shape
        if len(orig.shape) == 2 and should_transpose(pt_key, orig.shape):
            expected_shape = (orig.shape[1], orig.shape[0])

        if converted.shape != expected_shape:
            errors.append(
                f"Shape mismatch for {pt_key} → {flax_key}: "
                f"expected {expected_shape}, got {converted.shape}"
            )

        # NaN/Inf check
        if np.any(np.isnan(converted)):
            errors.append(f"NaN in {flax_key}")
        if np.any(np.isinf(converted)):
            errors.append(f"Inf in {flax_key}")

        # Value check (bfloat16 has ~2-3 significant decimal digits)
        orig_f32 = orig.astype(np.float32)
        if orig.ndim == 2 and should_transpose(pt_key, orig.shape):
            orig_f32 = orig_f32.T

        # Skip value check if shapes don't match (already reported above)
        if converted.shape != orig_f32.shape:
            continue

        converted_f32 = converted.astype(np.float32)

        max_diff = np.max(np.abs(orig_f32 - converted_f32))
        if max_diff > 0.02:  # bfloat16 tolerance (max quantization error ≈ 0.015 for randn)
            errors.append(
                f"Value mismatch for {pt_key} → {flax_key}: "
                f"max_diff={max_diff:.6f} (threshold: 0.02)"
            )

    return errors


# ─── CLI ENTRY POINT ──────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Convert Victoria's PyTorch checkpoint to MaxText/Orbax format"
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to checkpoint directory (model.safetensors + model_mapping.json)",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output directory for Orbax checkpoint",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=0,
        help="Training step number (for checkpoint naming)",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate conversion, don't save checkpoint",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip verification step (faster, less safe)",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("CARNALL-STAR3X — Checkpoint Conversion Runner")
    print("Victoria (PyTorch) → Qwen (MaxText/Orbax)")
    print("=" * 70)

    # Step 1: Load
    print("\n[STEP 1] Loading Victoria's checkpoint...")
    tensors, mapping_data = load_checkpoint(args.checkpoint)
    mapping = mapping_data.get("mapping", {})
    unmapped = mapping_data.get("unmapped", [])

    # Step 2: Convert
    print("\n[STEP 2] Converting tensors (PyTorch → Flax/JAX)...")
    flax_params = convert_tensors(tensors, mapping, unmapped)

    total_params = sum(v.size for v in jax.tree_util.tree_leaves(flax_params))
    print(f"[STEP 2] Total parameters: {total_params:,} ({total_params/1e9:.2f}B)")

    # Step 3: Verify
    if not args.skip_verify:
        print("\n[STEP 3] Verifying conversion...")
        errors = verify_checkpoint(tensors, flax_params, mapping)
        if errors:
            print(f"[STEP 3] ⚠ Found {len(errors)} issues:")
            for err in errors[:20]:
                print(f"  - {err}")
            if len(errors) > 20:
                print(f"  ... and {len(errors) - 20} more")
            # Don't fail on warnings — let user decide
            print("[STEP 3] Proceeding with save (review errors above)")
        else:
            print("[STEP 3] ✓ Verification passed — all checks clean")
    else:
        print("\n[STEP 3] Skipped (--skip-verify)")

    # Step 4: Save
    if not args.validate_only:
        print(f"\n[STEP 4] Saving Orbax checkpoint...")
        ckpt_path = save_orbax_checkpoint(flax_params, args.output, args.step)
        print(f"[STEP 4] ✓ Done → {ckpt_path}")
    else:
        print("\n[STEP 4] Skipped (--validate-only)")

    print("\n" + "=" * 70)
    print("Conversion complete. Ah-ha! D-Block. 🔥")
    print("=" * 70)


if __name__ == "__main__":
    main()
