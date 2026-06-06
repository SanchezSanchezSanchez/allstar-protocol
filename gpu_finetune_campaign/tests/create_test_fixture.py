#!/usr/bin/env python3
"""Create test fixtures for the checkpoint conversion pipeline.

Generates a minimal safetensors + mapping.json that exercises:
- Direct mappings (embed, norm, lm_head)
- Pattern mappings (attention, norms, MoE)
- 2D transpose logic
- 1D no-transpose (biases, norms)
- LoRA tensors
- Edge cases (unmapped tensors)

Usage:
    python tests/create_test_fixture.py
    python scripts/convert_to_orbax.py --checkpoint tests/fixtures/test_ckpt --dry-run
"""

import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file as save_safetensors


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "test_ckpt"


def create_test_checkpoint():
    """Create a minimal checkpoint directory for testing the converter."""
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)

    tensors = {}

    # ─── Direct mappings ─────────────────────────────────────────────
    # Embedding (2D, should NOT transpose)
    tensors["model.embed_tokens.weight"] = torch.from_numpy(np.random.randn(1000, 256).astype(np.float32))

    # Final norm (1D, no transpose)
    tensors["model.norm.weight"] = torch.from_numpy(np.random.randn(256).astype(np.float32))

    # LM head (2D, SHOULD transpose: [vocab, hidden] → [hidden, vocab])
    tensors["lm_head.weight"] = torch.from_numpy(np.random.randn(1000, 256).astype(np.float32))

    # ─── Layer 0: Attention ──────────────────────────────────────────
    tensors["model.layers.0.self_attn.q_proj.weight"] = torch.from_numpy(np.random.randn(256, 256).astype(np.float32))
    tensors["model.layers.0.self_attn.k_proj.weight"] = torch.from_numpy(np.random.randn(256, 256).astype(np.float32))
    tensors["model.layers.0.self_attn.v_proj.weight"] = torch.from_numpy(np.random.randn(256, 256).astype(np.float32))
    tensors["model.layers.0.self_attn.o_proj.weight"] = torch.from_numpy(np.random.randn(256, 256).astype(np.float32))

    # Layer norms (1D, no transpose)
    tensors["model.layers.0.input_layernorm.weight"] = torch.from_numpy(np.random.randn(256).astype(np.float32))
    tensors["model.layers.0.post_attention_layernorm.weight"] = torch.from_numpy(np.random.randn(256).astype(np.float32))
    tensors["model.layers.0.post_feedforward_layernorm.weight"] = torch.from_numpy(np.random.randn(256).astype(np.float32))

    # ─── Layer 0: MoE Router ─────────────────────────────────────────
    tensors["model.layers.0.mlp.gate.weight"] = torch.from_numpy(np.random.randn(256, 129).astype(np.float32))
    tensors["model.layers.0.mlp.gate.bias"] = torch.from_numpy(np.random.randn(129).astype(np.float32))

    # ─── Layer 0: Shared Expert ──────────────────────────────────────
    tensors["model.layers.0.mlp.shared_expert.gate_proj.weight"] = torch.from_numpy(np.random.randn(512, 256).astype(np.float32))
    tensors["model.layers.0.mlp.shared_expert.up_proj.weight"] = torch.from_numpy(np.random.randn(512, 256).astype(np.float32))
    tensors["model.layers.0.mlp.shared_expert.down_proj.weight"] = torch.from_numpy(np.random.randn(256, 512).astype(np.float32))

    # ─── Layer 0: Expert 0 (sparse) ──────────────────────────────────
    tensors["model.layers.0.mlp.experts.0.gate_proj.weight"] = torch.from_numpy(np.random.randn(512, 256).astype(np.float32))
    tensors["model.layers.0.mlp.experts.0.up_proj.weight"] = torch.from_numpy(np.random.randn(512, 256).astype(np.float32))
    tensors["model.layers.0.mlp.experts.0.down_proj.weight"] = torch.from_numpy(np.random.randn(256, 512).astype(np.float32))

    # ─── Layer 0: Expert 1 (sparse) ──────────────────────────────────
    tensors["model.layers.0.mlp.experts.1.gate_proj.weight"] = torch.from_numpy(np.random.randn(512, 256).astype(np.float32))
    tensors["model.layers.0.mlp.experts.1.up_proj.weight"] = torch.from_numpy(np.random.randn(512, 256).astype(np.float32))
    tensors["model.layers.0.mlp.experts.1.down_proj.weight"] = torch.from_numpy(np.random.randn(256, 512).astype(np.float32))

    # ─── LoRA tensors (2D, SHOULD transpose) ─────────────────────────
    tensors["model.layers.0.self_attn.q_proj.lora_A.weight"] = torch.from_numpy(np.random.randn(256, 16).astype(np.float32))
    tensors["model.layers.0.self_attn.q_proj.lora_B.weight"] = torch.from_numpy(np.random.randn(16, 256).astype(np.float32))
    tensors["model.layers.0.self_attn.v_proj.lora_A.weight"] = torch.from_numpy(np.random.randn(256, 16).astype(np.float32))
    tensors["model.layers.0.self_attn.v_proj.lora_B.weight"] = torch.from_numpy(np.random.randn(16, 256).astype(np.float32))

    # ─── Intentionally unmapped tensor ───────────────────────────────
    tensors["some.unknown.tensor"] = torch.from_numpy(np.random.randn(10).astype(np.float32))

    # ─── Save safetensors ────────────────────────────────────────────
    safetensors_path = FIXTURE_DIR / "model.safetensors"
    save_safetensors(tensors, str(safetensors_path))

    # ─── Build mapping ───────────────────────────────────────────────
    # Reuse the mapper from weight_conversion
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from gpu_finetune_campaign.models.weight_conversion import map_tensor_name

    mapping = {}
    unmapped = []
    for pt_key in tensors:
        flax_key = map_tensor_name(pt_key)
        if flax_key is not None:
            mapping[pt_key] = flax_key
        else:
            unmapped.append(pt_key)

    mapping_data = {
        "mapping": mapping,
        "unmapped": unmapped,
        "total_tensors": len(tensors),
        "mapped_tensors": len(mapping),
        "unmapped_tensors": len(unmapped),
    }

    mapping_path = FIXTURE_DIR / "model_mapping.json"
    with open(mapping_path, "w") as f:
        json.dump(mapping_data, f, indent=2)

    # ─── Training state ──────────────────────────────────────────────
    training_state = {
        "step": 500,
        "global_step": 500,
        "epoch": 0,
        "learning_rate": 1.8e-4,
        "eval_loss": 1.234,
    }
    with open(FIXTURE_DIR / "training_state.json", "w") as f:
        json.dump(training_state, f, indent=2)

    # ─── Report ──────────────────────────────────────────────────────
    print(f"[FIXTURE] Created: {FIXTURE_DIR}")
    print(f"[FIXTURE] Tensors: {len(tensors)}")
    print(f"[FIXTURE] Mapped: {len(mapping)}")
    print(f"[FIXTURE] Unmapped: {len(unmapped)}")
    print(f"[FIXTURE] Files: model.safetensors, model_mapping.json, training_state.json")

    # Print mapping details for verification
    print(f"\n[FIXTURE] Mapping table:")
    for pt_key, flax_key in sorted(mapping.items()):
        arr = tensors[pt_key]
        print(f"  {pt_key:60s} → {flax_key:55s} {arr.shape}")

    if unmapped:
        print(f"\n[FIXTURE] Unmapped:")
        for k in unmapped:
            print(f"  - {k}")

    return FIXTURE_DIR


if __name__ == "__main__":
    create_test_checkpoint()
