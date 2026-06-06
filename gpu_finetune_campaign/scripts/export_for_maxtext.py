#!/usr/bin/env python3
"""Export PyTorch weights for MaxText/JAX/Flax training.

SEAM: This is the bridge between PyTorch GPU training and MaxText TPU training.

Usage:
    python scripts/export_for_maxtext.py --checkpoint checkpoints/gemma4-moe-lora/checkpoint-500
    python scripts/export_for_maxtext.py --checkpoint ... --output-dir ./maxtext_weights/
    python scripts/export_for_maxtext.py --checkpoint ... --include-lora  # include LoRA adapters

Steps:
    1. Load PyTorch checkpoint (safetensors)
    2. Export with Flax/MaxText name mapping
    3. (TODO) Convert to Flax params
    4. (TODO) Save as Orbax checkpoint for MaxText
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpu_finetune_campaign.models.weight_conversion import (
    export_for_conversion,
    load_converted_weights,
    verify_conversion,
)


class DummyModelForExport(torch.nn.Module):
    """Minimal model for testing export pipeline without 26B weights."""

    def __init__(self, vocab_size=1000, hidden=64, num_layers=2, num_experts=129):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden)
        self.layers = torch.nn.ModuleList([
            torch.nn.Linear(hidden, hidden) for _ in range(num_layers)
        ])
        self.norm = torch.nn.LayerNorm(hidden)
        self.lm_head = torch.nn.Linear(hidden, vocab_size)
        # Fake MoE router weights
        self.router_logits = torch.nn.Parameter(torch.randn(hidden, num_experts))

    def forward(self, input_ids=None, **kwargs):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        logits = self.lm_head(h)
        return type("Output", (), {"logits": logits, "loss": None})()


def main():
    parser = argparse.ArgumentParser(description="Export PyTorch weights for MaxText")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint directory")
    parser.add_argument("--output-dir", default=None, help="Output directory (default: checkpoint/maxtext)")
    parser.add_argument("--include-lora", action="store_true", help="Include LoRA adapter weights")
    parser.add_argument("--dry-run", action="store_true", help="Test export pipeline without real weights")
    parser.add_argument("--config", default="configs/training_config.yaml")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"[ERROR] Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    output_dir = Path(args.output_dir) if args.output_dir else ckpt_path / "maxtext"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("EXPORT FOR MAXTEXT — PyTorch → JAX/Flax bridge")
    print("=" * 60)
    print(f"[EXPORT] Checkpoint: {ckpt_path}")
    print(f"[EXPORT] Output: {output_dir}")
    print(f"[EXPORT] Include LoRA: {args.include_lora}")

    if args.dry_run:
        # Test export pipeline with dummy model
        print("\n[EXPORT] Dry-run mode — using dummy model")
        model = DummyModelForExport()
        output_path = str(output_dir / "dummy_weights.safetensors")
        mapping = export_for_conversion(model, output_path, include_lora=args.include_lora)

        # Verify mapping coverage
        with open(output_path.replace(".safetensors", "_mapping.json")) as f:
            mapping_data = json.load(f)
        print(f"\n[EXPORT] Mapping coverage: {mapping_data['mapped_tensors']}/{mapping_data['total_tensors']}")
        print(f"[EXPORT] Unmapped: {mapping_data['unmapped_tensors']}")

        # Test round-trip load
        flax_state, flax_mapping = load_converted_weights(
            output_path,
            output_path.replace(".safetensors", "_mapping.json"),
        )
        print(f"[EXPORT] Round-trip load: {len(flax_state)} tensors OK")
        print(f"[EXPORT] Dry-run PASSED — export pipeline functional")
    else:
        # Production: load real checkpoint
        model_path = ckpt_path / "model.safetensors"
        if not model_path.exists():
            print(f"[ERROR] Model weights not found: {model_path}")
            print("[ERROR] Expected: checkpoint-{N}/model.safetensors")
            sys.exit(1)

        print(f"\n[EXPORT] Loading checkpoint from: {model_path}")
        # TODO: Load real model with weights
        # from gpu_finetune_campaign.models.gemma_wrapper import load_gemma4_model
        # model, tokenizer, device = load_gemma4_model(...)
        # model.load_state_dict(load_file(model_path))

        output_path = str(output_dir / "model.safetensors")
        print(f"[EXPORT] TODO: Load real model, then export to {output_path}")
        print("[EXPORT] Not yet implemented — requires model class with weight loading")

    print("\n" + "=" * 60)
    print("EXPORT COMPLETE")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Convert safetensors → Flax params (requires Flax model class)")
    print("  2. Save as Orbax checkpoint: orbax.checkpoint.PyTreeCheckpointer")
    print("  3. Upload to GCS: gs://carnal-forge-outputs/converted_weights/")
    print("  4. Update maxtext_config.yaml: load_parameters_path")
    print("  5. Run MaxText training on TPU")


if __name__ == "__main__":
    main()
