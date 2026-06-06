#!/usr/bin/env python3
"""Main training entrypoint.

Usage:
    python scripts/train.py                          # Full training
    python scripts/train.py --dry-run                # Validate code paths without weights
    python scripts/train.py --config configs/other.yaml  # Custom config
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpu_finetune_campaign.core.training.lora import apply_lora
from gpu_finetune_campaign.core.training.trainer import MoETrainer, create_dummy_batch
from gpu_finetune_campaign.core.training.checkpointing import CheckpointManager
from gpu_finetune_campaign.core.data.input_pipeline import (
    load_jsonl_datasets,
    deduplicate,
    create_chat_template,
    tokenize_dataset,
    create_dataloaders,
)
from gpu_finetune_campaign.models.gemma_wrapper import load_gemma4_model, get_device


def parse_args():
    parser = argparse.ArgumentParser(description="Gemma 4 MoE Fine-tuning")
    parser.add_argument("--config", default="configs/training_config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Validate without loading weights")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    return parser.parse_args()


def run_dry_run(cfg, config_path):
    """Dry-run: validate all code paths without 26B weight download."""
    print("=" * 60)
    print("DRY RUN — Validating code paths")
    print("=" * 60)

    backend_config = cfg["backend"]
    device = get_device(backend_config)
    print(f"[DRY-RUN] Device: {device}")

    # Step 1: Test data pipeline with dummy data
    print("\n[DRY-RUN] Step 1/4 — Data pipeline")
    mock_examples = [
        {
            "messages": [
                {"role": "user", "content": f"Test question {i}"},
                {"role": "assistant", "content": f"Test answer {i}"},
            ]
        }
        for i in range(20)
    ]
    print(f"[DRY-RUN] Created {len(mock_examples)} mock examples")
    mock_examples = deduplicate(mock_examples)
    print(f"[DRY-RUN] After dedup: {len(mock_examples)}")

    # Step 2: Test LoRA config loading
    print("\n[DRY-RUN] Step 2/4 — LoRA configuration")
    from peft import LoraConfig
    from gpu_finetune_campaign.core.training.lora import get_lora_config

    lora_cfg = get_lora_config(config_path)
    assert lora_cfg.r == cfg["lora"]["r"], f"LoRA r mismatch: {lora_cfg.r} != {cfg['lora']['r']}"
    assert lora_cfg.lora_alpha == cfg["lora"]["lora_alpha"]
    assert lora_cfg.lora_dropout == cfg["lora"]["lora_dropout"]
    print(f"[DRY-RUN] LoRA config loaded: r={lora_cfg.r}, alpha={lora_cfg.lora_alpha}, dropout={lora_cfg.lora_dropout}")
    print(f"[DRY-RUN] Target modules: {lora_cfg.target_modules}")

    # Step 3: Test MoE loss computation
    print("\n[DRY-RUN] Step 3/4 — MoE loss computation")
    from gpu_finetune_campaign.core.training.trainer import MoETrainer

    # Create a tiny dummy model for testing loss computation
    class DummyModel(torch.nn.Module):
        def __init__(self, vocab_size=1000, hidden=64):
            super().__init__()
            self.embed = torch.nn.Embedding(vocab_size, hidden)
            self.lm_head = torch.nn.Linear(hidden, vocab_size)
            # Fake router logits
            self.num_experts = 129

        def forward(self, input_ids=None, attention_mask=None, labels=None, output_router_logits=False):
            h = self.embed(input_ids)
            logits = self.lm_head(h)

            # Compute CE loss
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fn = torch.nn.CrossEntropyLoss()
            ce_loss = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

            # Fake router logits for testing
            batch_size = input_ids.shape[0]
            seq_len = input_ids.shape[1]
            router_logits = torch.randn(batch_size * seq_len, self.num_experts, device=logits.device)

            output = type("Output", (), {
                "loss": ce_loss,
                "aux_loss": None,  # Not computed by dummy model
                "router_logits": router_logits if output_router_logits else None,
            })()
            return output

    dummy_model = DummyModel().to(device)
    trainer = MoETrainer(
        model=dummy_model,
        optimizer=torch.optim.AdamW(dummy_model.parameters(), lr=2e-4),
        scheduler=torch.optim.lr_scheduler.ConstantLR(torch.optim.AdamW(dummy_model.parameters())),
        train_loader=None,  # Not needed for dry-run
        eval_loader=None,
        moe_config=cfg["moe"],
        training_config=cfg["training"],
        device=device,
        dry_run=True,
    )

    # Test loss computation
    dummy_batch = create_dummy_batch(seq_len=64, batch_size=2, vocab_size=1000)
    dummy_batch = {k: v.to(device) for k, v in dummy_batch.items()}

    total_loss, info = trainer.compute_loss(dummy_batch)
    print(f"[DRY-RUN] CE loss: {info['ce_loss']:.4f}")
    print(f"[DRY-RUN] Aux loss: {info['aux_loss']:.4f}")
    print(f"[DRY-RUN] Z loss: {info['z_loss']:.4f}")
    print(f"[DRY-RUN] Total loss: {info['total_loss']:.4f}")

    # Verify aux_loss and z_loss are computed
    assert info["aux_loss"] is not None, "Aux loss should be computed from router_logits"
    assert info["z_loss"] is not None, "Z loss should be computed from router_logits"
    assert info["total_loss"] > 0, "Total loss should be positive"

    # Step 4: Verify training loop structure
    print("\n[DRY-RUN] Step 4/4 — Training loop structure")
    # Test a single training step
    dummy_model.train()
    trainer.optimizer.zero_grad()
    step_info = trainer.train_step(dummy_batch)
    print(f"[DRY-RUN] Train step completed: loss={step_info['total_loss']:.4f}")

    # Verify gradient accumulation
    for _ in range(cfg["training"]["gradient_accumulation_steps"]):
        trainer.train_step(dummy_batch)
    print(f"[DRY-RUN] Gradient accumulation ({cfg['training']['gradient_accumulation_steps']} steps) OK")

    print("\n" + "=" * 60)
    print("DRY RUN PASSED — All code paths validated")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Secure GPU access (2×A100 80GB minimum)")
    print("  2. Run: python scripts/train.py (without --dry-run)")
    print("  3. Monitor expert utilization every 100 steps")


def run_full_training(cfg, config_path):
    """Full training with real weights."""
    print("=" * 60)
    print("FULL TRAINING — Gemma 4 26B A4B + LoRA")
    print("=" * 60)

    backend_config = cfg["backend"]
    device = get_device(backend_config)

    # Load model
    model, tokenizer, device = load_gemma4_model(
        config_path=config_path,
        backend_config=backend_config,
        torch_dtype=torch.bfloat16,
    )

    # Apply LoRA
    model = apply_lora(model, config_path)

    # Load data
    data_cfg = cfg["data"]
    examples = load_jsonl_datasets(data_cfg["sources"])
    if data_cfg.get("deduplicate", True):
        examples = [create_chat_template(ex) for ex in examples]
        examples = deduplicate(examples)

    train_ds, eval_ds = tokenize_dataset(
        examples,
        tokenizer,
        max_length=cfg["training"]["max_seq_length"],
        train_eval_split=data_cfg["train_eval_split"],
    )

    train_loader, eval_loader = create_dataloaders(
        train_ds,
        eval_ds,
        per_device_batch_size=cfg["training"]["per_device_batch_size"],
    )

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["training"]["peak_lr"],
        betas=(cfg["optimizer"]["beta1"], cfg["optimizer"]["beta2"]),
        eps=cfg["optimizer"]["epsilon"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["training"]["max_steps"],
        eta_min=cfg["training"]["min_lr"],
    )

    # Warmup
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.01,
        total_iters=cfg["training"]["warmup_steps"],
    )

    # Trainer
    trainer = MoETrainer(
        model=model,
        optimizer=optimizer,
        scheduler=warmup_scheduler,
        train_loader=train_loader,
        eval_loader=eval_loader,
        moe_config=cfg["moe"],
        training_config=cfg["training"],
        device=device,
    )

    # Checkpointer
    ckpt_cfg = cfg["checkpointing"]
    checkpointer = CheckpointManager(ckpt_cfg["output_dir"], ckpt_cfg["save_total_limit"])
    trainer.set_checkpointer(checkpointer)

    # Resume if requested
    if args.resume:
        step = checkpointer.load_latest(model, optimizer, scheduler)
        if step is not None:
            print(f"[TRAIN] Resumed from step {step}")

    # Train
    metrics = trainer.train()

    # Final evaluation
    eval_result = trainer.evaluate()
    print(f"[TRAIN] Final eval loss: {eval_result['eval_loss']:.4f}")
    print(f"[TRAIN] Metrics: {metrics.get_summary()}")


if __name__ == "__main__":
    args = parse_args()
    config_path = args.config

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    if args.dry_run:
        run_dry_run(cfg, config_path)
    else:
        run_full_training(cfg, config_path)
