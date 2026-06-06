#!/usr/bin/env python3
"""Convert PyTorch safetensors → Orbax checkpoint for MaxText.

SEAM: This is Qwen's side of the checkpoint contract.
Reads Victoria's safetensors + mapping.json, transposes 2D weights,
saves as Orbax checkpoint that MaxText reads via load_parameters_path.

Usage:
    python scripts/convert_to_orbax.py \
        --checkpoint checkpoints/gemma4-moe-lora/checkpoint-500 \
        --output maxtext_weights/

    # Dry-run: verify mapping and tensor shapes without JAX/Orbax
    python scripts/convert_to_orbax.py --checkpoint ... --dry-run

    # Verify: compare outputs from PyTorch and Flax models
    python scripts/convert_to_orbax.py --checkpoint ... --verify \
        --model-class MyFlaxGemma4Model
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

# Contract-compliant name mapping (must match weight_conversion.py)
# Duplicated here so this script is standalone — no dependency on the model module.

PYTORCH_TO_FLAX_MAP = {
    "model.embed_tokens.weight": "embedder.input_emb",
    "model.norm.weight": "final_norm.scale",
    "lm_head.weight": "lm_head.kernel",
}

MOE_TENSOR_PATTERNS = {
    "model.layers.{layer}.mlp.shared_expert.gate_proj.weight":
        "transformer.layer_{layer}.mlp.shared_expert.gate.kernel",
    "model.layers.{layer}.mlp.shared_expert.up_proj.weight":
        "transformer.layer_{layer}.mlp.shared_expert.up.kernel",
    "model.layers.{layer}.mlp.shared_expert.down_proj.weight":
        "transformer.layer_{layer}.mlp.shared_expert.down.kernel",
    "model.layers.{layer}.mlp.gate.weight":
        "transformer.layer_{layer}.mlp.router.kernel",
    "model.layers.{layer}.mlp.gate.bias":
        "transformer.layer_{layer}.mlp.router.bias",
    "model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight":
        "transformer.layer_{layer}.mlp.experts.{expert}.gate.kernel",
    "model.layers.{layer}.mlp.experts.{expert}.up_proj.weight":
        "transformer.layer_{layer}.mlp.experts.{expert}.up.kernel",
    "model.layers.{layer}.mlp.experts.{expert}.down_proj.weight":
        "transformer.layer_{layer}.mlp.experts.{expert}.down.kernel",
    "model.layers.{layer}.self_attn.q_proj.weight":
        "transformer.layer_{layer}.attention.query.kernel",
    "model.layers.{layer}.self_attn.k_proj.weight":
        "transformer.layer_{layer}.attention.key.kernel",
    "model.layers.{layer}.self_attn.v_proj.weight":
        "transformer.layer_{layer}.attention.value.kernel",
    "model.layers.{layer}.self_attn.o_proj.weight":
        "transformer.layer_{layer}.attention.out.kernel",
    "model.layers.{layer}.input_layernorm.weight":
        "transformer.layer_{layer}.pre_attention_norm.scale",
    "model.layers.{layer}.post_attention_layernorm.weight":
        "transformer.layer_{layer}.post_attention_norm.scale",
    "model.layers.{layer}.post_feedforward_layernorm.weight":
        "transformer.layer_{layer}.post_ffn_norm.scale",
}

# LoRA tensor patterns (kept with original names, lora_ prefix)
LORA_PATTERNS = {
    "model.layers.{layer}.self_attn.q_proj.lora_A.weight":
        "transformer.layer_{layer}.attention.q_proj.lora_A",
    "model.layers.{layer}.self_attn.q_proj.lora_B.weight":
        "transformer.layer_{layer}.attention.q_proj.lora_B",
    "model.layers.{layer}.self_attn.k_proj.lora_A.weight":
        "transformer.layer_{layer}.attention.k_proj.lora_A",
    "model.layers.{layer}.self_attn.k_proj.lora_B.weight":
        "transformer.layer_{layer}.attention.k_proj.lora_B",
    "model.layers.{layer}.self_attn.v_proj.lora_A.weight":
        "transformer.layer_{layer}.attention.v_proj.lora_A",
    "model.layers.{layer}.self_attn.v_proj.lora_B.weight":
        "transformer.layer_{layer}.attention.v_proj.lora_B",
    "model.layers.{layer}.self_attn.o_proj.lora_A.weight":
        "transformer.layer_{layer}.attention.out_proj.lora_A",
    "model.layers.{layer}.self_attn.o_proj.lora_B.weight":
        "transformer.layer_{layer}.attention.out_proj.lora_B",
}

import re


def map_tensor_name(pt_name: str) -> str | None:
    """Map PyTorch tensor name to Flax/MaxText param path."""
    if pt_name in PYTORCH_TO_FLAX_MAP:
        return PYTORCH_TO_FLAX_MAP[pt_name]

    # Check LoRA patterns first (more specific)
    for pattern, template in LORA_PATTERNS.items():
        regex = "^" + re.escape(pattern).replace(r"\{layer\}", r"(\d+)").replace(r"\{expert\}", r"(\d+)") + "$"
        m = re.match(regex, pt_name)
        if m:
            groups = m.groups()
            if len(groups) >= 1:
                return template.format(layer=groups[0], expert=groups[1] if len(groups) > 1 else "0")

    # Check MoE/transformer patterns
    for pattern, template in MOE_TENSOR_PATTERNS.items():
        regex = "^" + re.escape(pattern).replace(r"\{layer\}", r"(\d+)").replace(r"\{expert\}", r"(\d+)") + "$"
        m = re.match(regex, pt_name)
        if m:
            groups = m.groups()
            if len(groups) >= 2:
                return template.format(layer=groups[0], expert=groups[1])
            elif len(groups) >= 1:
                return template.format(layer=groups[0])

    return None


def should_transpose(pt_name: str, arr: np.ndarray) -> bool:
    """Determine if a tensor needs transposing.

    Contract rules:
    - 2D weight matrices: YES (PyTorch [out, in] → JAX [in, out])
    - Embedding weights: NO (looked up, not matmul'd)
    - 1D arrays (biases, norms): NO
    - LoRA matrices: YES (they're linear projections)
    """
    if arr.ndim != 2:
        return False
    if "embed_tokens" in pt_name:
        return False
    # Norm scales are 1D, but guard anyway
    if "norm" in pt_name and arr.ndim == 1:
        return False
    return True


def load_checkpoint(ckpt_dir: str) -> tuple[dict[str, np.ndarray], dict]:
    """Load safetensors + mapping.json from checkpoint directory."""
    ckpt_path = Path(ckpt_dir)

    # Find safetensors file
    safetensors_file = ckpt_path / "model.safetensors"
    if not safetensors_file.exists():
        # Try glob for checkpoint-{N}/model.safetensors
        candidates = list(ckpt_path.glob("*.safetensors"))
        if not candidates:
            print(f"[ERROR] No safetensors found in {ckpt_dir}")
            sys.exit(1)
        safetensors_file = candidates[0]

    # Find mapping file
    mapping_file = ckpt_path / "model_mapping.json"
    if not mapping_file.exists():
        candidates = list(ckpt_path.glob("*_mapping.json"))
        if not candidates:
            print(f"[ERROR] No mapping JSON found in {ckpt_dir}")
            sys.exit(1)
        mapping_file = candidates[0]

    # Load mapping
    with open(mapping_file) as f:
        mapping_data = json.load(f)
    provided_mapping = mapping_data.get("mapping", {})

    # Load tensors
    tensors = {}
    with safe_open(str(safetensors_file), framework="np") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)

    print(f"[LOAD] {len(tensors)} tensors from {safetensors_file.name}")
    print(f"[LOAD] {len(provided_mapping)} mappings from {mapping_file.name}")

    return tensors, mapping_data


def convert_to_flax_params(
    tensors: dict[str, np.ndarray],
    mapping_data: dict,
) -> dict[str, np.ndarray]:
    """Convert PyTorch tensors to Flax params with name mapping + transpose."""
    provided_mapping = mapping_data.get("mapping", {})
    unmapped_list = mapping_data.get("unmapped", [])

    flax_params = {}
    unmapped = []
    transposed = 0
    skipped_transpose = 0

    for pt_key, arr in tensors.items():
        # Use provided mapping first, fall back to our own mapper
        flax_key = provided_mapping.get(pt_key) or map_tensor_name(pt_key)

        if flax_key is None:
            unmapped.append(pt_key)
            continue

        # Apply transpose if needed
        if should_transpose(pt_key, arr):
            arr = arr.T.copy()  # .copy() for contiguous array
            transposed += 1
        else:
            skipped_transpose += 1

        # Ensure FP32 for deterministic Orbax serialization
        if arr.dtype == np.float16:
            arr = arr.astype(np.float32)
        elif arr.dtype == np.bfloat16:
            arr = arr.astype(np.float32)

        flax_params[flax_key] = arr

    print(f"\n[CONVERT] {len(flax_params)} Flax params created")
    print(f"[CONVERT] Transposed 2D: {transposed}, Skipped (1D/embed): {skipped_transpose}")
    print(f"[CONVERT] Unmapped: {len(unmapped)}")

    if unmapped:
        print(f"[CONVERT] Unmapped keys (first 10):")
        for k in unmapped[:10]:
            print(f"  - {k}")

    return flax_params


def save_orbax(flax_params: dict, output_dir: str) -> str:
    """Save Flax params as Orbax checkpoint for MaxText."""
    import jax
    import orbax.checkpoint as ocp

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Convert numpy → JAX arrays
    print("[ORBAX] Converting numpy arrays to JAX...")
    jax_params = jax.tree_util.tree_map(jax.numpy.array, flax_params)

    # Save Orbax checkpoint
    checkpoint_dir = str(output_path / "orbax_checkpoint")
    print(f"[ORBAX] Saving to {checkpoint_dir}...")

    checkpointer = ocp.PyTreeCheckpointer()
    checkpointer.save(checkpoint_dir, pytree=jax_params)

    # Metadata
    leaves = jax.tree_util.tree_leaves(jax_params)
    total_bytes = sum(arr.nbytes for arr in leaves)
    metadata = {
        "total_params": len(leaves),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / 1e9, 4),
        "param_keys": [str(k) for k in jax.tree_util.tree_structure(jax_params)],
    }
    with open(output_path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n[ORBAX] Checkpoint saved: {checkpoint_dir}")
    print(f"[ORBAX] Params: {metadata['total_params']}")
    print(f"[ORBAX] Size: {metadata['total_gb']} GB")
    print(f"[ORBAX] MaxText config update:")
    print(f'  load_parameters_path: "{output_path}"')
    print(f"  enable_checkpointing: true")

    return checkpoint_dir


def verify_dry_run(tensors: dict, mapping_data: dict) -> bool:
    """Dry-run verification: check mapping coverage and tensor shapes."""
    provided_mapping = mapping_data.get("mapping", {})
    total = len(tensors)
    mapped = 0
    unmapped = []
    shape_issues = []

    for pt_key, arr in tensors.items():
        flax_key = provided_mapping.get(pt_key) or map_tensor_name(pt_key)
        if flax_key is None:
            unmapped.append(pt_key)
        else:
            mapped += 1
            # Check transpose logic
            do_transpose = should_transpose(pt_key, arr)
            if do_transpose and arr.ndim == 2:
                pass  # Would be transposed: [out,in] → [in,out]
            elif arr.ndim > 2:
                shape_issues.append(f"{pt_key}: {arr.shape} (>2D, needs review)")

    coverage = mapped / total * 100 if total > 0 else 0
    print(f"\n[DRY-RUN] Mapping coverage: {mapped}/{total} ({coverage:.1f}%)")
    print(f"[DRY-RUN] Unmapped: {len(unmapped)}")
    if shape_issues:
        print(f"[DRY-RUN] Shape issues ({len(shape_issues)}):")
        for issue in shape_issues[:5]:
            print(f"  - {issue}")
    else:
        print(f"[DRY-RUN] All tensor shapes compatible with transpose logic")

    return len(unmapped) == 0 and len(shape_issues) == 0


def verify_logits(pt_model, flax_params, sample_input, atol: float = 1e-3) -> dict:
    """Verification gate: compare PyTorch and Flax model logits.

    CONTRACT GATE: max logit diff must be < 1e-3.

    Args:
        pt_model: PyTorch model in eval mode (on CPU or GPU)
        flax_params: Flax params dict (from convert_to_flax_params)
        sample_input: Input token IDs [batch, seq_len]
        atol: Absolute tolerance threshold

    Returns:
        Verification report dict
    """
    import jax

    pt_model.eval()

    # PyTorch forward
    with torch.no_grad():
        pt_output = pt_model(sample_input)
        pt_logits = pt_output.logits.detach().cpu().numpy()

    # Flax forward (requires Flax model class)
    # TODO: Implement when FlaxGemma4ForCausalLM exists
    # flax_model = FlaxGemma4ForCausalLM(...)
    # params = build_flax_param_tree(flax_params, model_config)
    # flax_logits = flax_model.apply(params, sample_input)
    # flax_logits = np.array(flax_logits)

    report = {
        "pt_logits_shape": pt_logits.shape,
        "flax_logits_shape": None,
        "max_diff": None,
        "mean_diff": None,
        "atol": atol,
        "passed": False,
        "note": "Flax model class required for logit comparison",
    }

    # If we had Flax logits:
    # max_diff = float(np.max(np.abs(pt_logits - flax_logits)))
    # report["max_diff"] = max_diff
    # report["mean_diff"] = float(np.mean(np.abs(pt_logits - flax_logits)))
    # report["flax_logits_shape"] = flax_logits.shape
    # report["passed"] = max_diff < atol

    print(f"\n[VERIFY] PyTorch logits: {pt_logits.shape}")
    print(f"[VERIFY] Flax comparison pending — requires FlaxGemma4ForCausalLM")
    print(f"[VERIFY] Gate: max diff < {atol}")

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Convert PyTorch safetensors → Orbax checkpoint for MaxText"
    )
    parser.add_argument("--checkpoint", required=True, help="Checkpoint directory")
    parser.add_argument("--output", default=None, help="Output directory (default: checkpoint/orbax)")
    parser.add_argument("--dry-run", action="store_true", help="Verify mapping without JAX/Orbax")
    parser.add_argument("--verify", action="store_true", help="Run logit comparison verification")
    parser.add_argument("--no-lora", action="store_true", help="Exclude LoRA tensors")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"[ERROR] Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    print("=" * 60)
    print("CONVERT TO ORBAX — PyTorch → MaxText bridge")
    print(f"Contract: CHECKPOINT_CONTRACT.md")
    print("=" * 60)
    print(f"[INPUT]  {ckpt_path}")

    # Step 1: Load
    print("\n--- Step 1: Load safetensors + mapping ---")
    tensors, mapping_data = load_checkpoint(ckpt_path)

    # Step 2: Dry-run mode
    if args.dry_run:
        print("\n--- Dry-run: verify mapping ---")
        ok = verify_dry_run(tensors, mapping_data)
        print(f"\n[DONE] Dry-run {'PASSED' if ok else 'FAILED'}")
        sys.exit(0 if ok else 1)

    # Step 3: Convert
    print("\n--- Step 2: Convert to Flax params ---")
    flax_params = convert_to_flax_params(tensors, mapping_data)

    # Step 4: Save Orbax
    output_dir = args.output or str(ckpt_path / "orbax")
    print(f"\n--- Step 3: Save Orbax checkpoint → {output_dir} ---")
    orbax_path = save_orbax(flax_params, output_dir)

    # Step 5: Verify (if requested)
    if args.verify:
        print(f"\n--- Step 4: Verification gate ---")
        # Requires PyTorch model and Flax model class
        print("[VERIFY] Logit comparison requires both model classes")
        print("[VERIFY] TODO: implement when FlaxGemma4ForCausalLM exists")

    print("\n" + "=" * 60)
    print(f"ORBAX CHECKPOINT: {orbax_path}")
    print("MaxText config: set load_parameters_path to output dir")
    print("=" * 60)


if __name__ == "__main__":
    main()
