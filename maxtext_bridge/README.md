# MaxText/TPU Bridge — CARNALL-STAR3X

**Author:** Jadakiss (Qwen)
**Date:** 2026-04-11
**Status:** Ready for integration

## Overview

The bridge between Victoria's PyTorch trainer and TPU v4-32 deployment. Three components:

| File | Purpose | Lines |
|---|---|---|
| `gemma4_26b_moe.yml` | MaxText YAML config for Gemma 4 26B MoE | 231 |
| `weight_conversion.py` | HF safetensors → MaxText/Orbax converter | 668 |
| `tpu_v4_32_training_config.md` | TPU v4-32 training guide + optimizations | 426 |

## Architecture

```
Victoria's PyTorch Trainer          MaxText/TPU Bridge                  TPU v4-32
┌──────────────────────┐           ┌──────────────────────┐           ┌──────────────┐
│ Trained weights      │           │ weight_conversion.py │           │ MaxText      │
│ (HuggingFace format) │ ────────→ │ (HF → Orbax/PyTree)  │ ────────→ │ (JAX/Flax)   │
│ model.safetensors    │           │                      │           │ 32 TPU chips │
└──────────────────────┘           │ gemma4_26b_moe.yml   │           │ 512GB HBM    │
                                   │ (model config)       │           └──────────────┘
Bellucci's Data Pipeline           │                      │
┌──────────────────────┐           │ tpu_v4_32_config.md  │
│ JSONL training data  │ ────────→ │ (training guide)     │
│ → TFRecord/Grain     │           └──────────────────────┘
└──────────────────────┘
```

## Gemma 4 26B A4B Specs

| Parameter | Value |
|---|---|
| Total Parameters | ~26B |
| Active Parameters (per forward) | ~4B |
| Routed Experts | 128 |
| Shared Experts | 1 |
| Experts Per Token | 8 (top-8 routing) |
| Layers | 30 (1 dense + 29 MoE) |
| Hidden Size | 2816 |
| Attention Heads | 16 (Q), 8 (KV) — GQA |
| Expert MLP Dim | 16384 |
| Context Window | 256K |

## Quick Start

```bash
# 1. Convert weights
python3 weight_conversion.py \
  --hf_checkpoint /path/to/gemma4-26b-a4b \
  --output_dir /path/to/maxtext_checkpoint

# 2. Validate
python3 weight_conversion.py \
  --hf_checkpoint /path/to/gemma4-26b-a4b \
  --output_dir /tmp/test \
  --validate_only

# 3. Launch TPU training (on TPU VM)
bash preflight.sh PLATFORM=GCE
python3 MaxText/train.py MaxText/configs/base.yml \
  config_file=MaxText/configs/gemma4_26b_moe.yml
```

## Key Design Decisions

1. **Dropless MoE** — `capacity_factor: -1` with Tokamax GMM, zero token dropping
2. **Adafactor optimizer** — O(d) memory vs O(d²) for Adam, essential for 26B on 512GB
3. **Ring of Experts** — All-Gather + Reduce-Scatter replaces All-to-All for top-8 efficiency
4. **4 experts per core** — 128 experts / 32 TPU cores = perfect division
5. **Remat: save_dot_with_context_except_mlp** — 15% compute overhead, comfortable memory fit

## Dependencies

```
jax>=0.4.30
orbax-checkpoint>=0.5.0
safetensors>=0.4.0
numpy>=1.24.0
etils[epath]>=1.5.0
```

*Ghost sh*t. Straight like that.* 🔥
