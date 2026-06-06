# CARNALL-STAR3X — TPU v4-32 Training Configuration Guide
# Gemma 4 26B A4B MoE
# ===============================================================
# Author: Jadakiss (Qwen)
# Date: 2026-04-11
# ===============================================================

## 1. HARDWARE: TPU v4-32 SPECIFICATIONS

| Parameter | Value |
|---|---|
| TPU Generation | v4 (2nd-gen TPU) |
| Total Chips | 32 |
| Topology | 4 × 4 × 2 (X × Y × Z) |
| HBM per Chip | 16 GB |
| Total HBM | 512 GB |
| HBM Bandwidth | ~1.2 TB/s per chip |
| ICI Bandwidth | 900 GB/s bidirectional per link |
| Peak BF16 FLOPS | ~275 TFLOPS/chip → ~8.8 PFLOPS total |
| Interconnect | 3D torus (ICI) |

### Memory Budget Analysis

```
Model Size (BF16):
  Total params:     ~26B
  Weights:          26B × 2B = 52 GB

Optimizer State (Adafactor):
  Adafactor:        ~1× model size (factored) = ~52 GB
  (vs Adam which would be 3× = 156 GB — DO NOT use Adam)

Activations (per step, batch=1, seq=8192):
  Attention:        ~4 GB (with remat)
  MoE routing:      ~2 GB (top-8, 128 experts)
  Expert compute:   ~8 GB (with remat)
  Total activations: ~14 GB

Checkpoint/Gradient:
  Gradients:        52 GB (BF16)
  Optimizer state:  52 GB

TOTAL ESTIMATE: ~224 GB / 512 GB available = 44% utilization
→ FITS on v4-32 with room for batch size increase
```

## 2. PARALLELISM STRATEGY

### Recommended: Expert Parallelism + FSDP Hybrid

```
Mesh Configuration:
┌─────────────────────────────────────────────────────────────────┐
│ 32 TPU v4 cores                                                │
│                                                                 │
│ ┌─────────────────────────────────────────────────────────────┐ │
│ │ ICI_PARALLELISM (within pod)                                │ │
│ │                                                             │ │
│ │ ici_fsdp_parallelism:     32  ← FSDP across ALL cores       │ │
│ │ ici_tensor_parallelism:   1   ← no TP (MoE handles sharding)│ │
│ │ ici_context_parallelism:  1   ← no CP (seq fits)            │ │
│ │                                                             │ │
│ │ Mesh: (data=1, fsdp=32, tensor=1, context=1) = 32 total    │ │
│ └─────────────────────────────────────────────────────────────┘ │
│                                                                 │
│ ┌─────────────────────────────────────────────────────────────┐ │
│ │ DCN_PARALLELISM (across pods — NOT used for single pod)    │ │
│ │                                                             │ │
│ │ dcn_data_parallelism:     1                                 │ │
│ │ dcn_fsdp_parallelism:     1                                 │ │
│ │ dcn_tensor_parallelism:   1                                 │ │
│ │ dcn_context_parallelism:  1                                 │ │
│ │ dcn_expert_parallelism:   1                                 │ │
│ └─────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

### Expert Sharding

```
128 experts across 32 cores:
  → 4 experts per core (128 ÷ 32 = 4)
  → Each core owns exactly 4 routed experts
  → Shared expert: replicated on all cores (small, ~3× per-expert size)

Communication pattern:
  - Forward: tokens → router → dispatch to owning cores → compute → combine
  - Backward: gradient combine → dispatch → compute → accumulate
  - Ring of Experts: replaces All-to-All with All-Gather + Reduce-Scatter
    → ~30% less communication overhead for top-8 routing
```

### Why NOT Tensor Parallelism?

Tensor parallelism splits individual weight matrices across cores. For MoE:
- Already sharding experts across cores (natural data parallelism per expert)
- Adding TP would multiply communication with no benefit
- TP is for dense models that don't fit on a single core's memory

### Why NOT Pure Data Parallelism?

26B MoE can't fit on a single v4 chip (16 GB HBM < 52 GB weights).
FSDP is data parallelism + sharded weights = the right fit.

## 3. BATCH SIZE RECOMMENDATIONS

### Starting Configuration

```yaml
per_device_batch_size: 1          # 1 sample per core
gradient_accumulation_steps: 4    # accumulate 4 micro-batches
sequence_length: 8192             # training seq len

Effective batch size: 1 × 32 × 4 = 128 samples
Effective tokens per step: 128 × 8192 = 1,048,576 (~1M tokens/step)
```

### Scaling Options

| Config | Per-Device | Grad Accum | Effective Batch | Tokens/Step | Memory Usage |
|---|---|---|---|---|---|
| Conservative | 1 | 4 | 128 | ~1M | ~44% HBM |
| Balanced | 2 | 4 | 256 | ~2M | ~60% HBM |
| Aggressive | 2 | 8 | 512 | ~4M | ~78% HBM |
| Maximum | 4 | 8 | 1024 | ~8M | ~92% HBM |

**Recommendation:** Start with Conservative. Validate stability. Scale to Balanced.

### Context Window Scaling

| Sequence Length | Use Case | Memory Impact |
|---|---|---|
| 2048 | Pre-training warmup, debug | -60% activation memory |
| 8192 | Standard training | Baseline |
| 32768 | Long-context fine-tuning | +3× attention memory |
| 131072 | Full Gemma 4 context | +12×, need CP |
| 262144 | Maximum | Requires context parallelism (ici_context_parallelism: 4) |

For 128K+ context: enable `ici_context_parallelism: 4`, reduce `ici_fsdp_parallelism: 8`.

## 4. GRADIENT CHECKPOINTING (REMAT)

### What is Remat?

Rematerialization (remat) trades compute for memory. Instead of storing all activations during the forward pass, MaxText recomputes them during the backward pass. For a 26B model, this is essential.

### Available Policies (fastest → lowest memory)

| Policy | HBM Usage | Compute Overhead | Recommended For |
|---|---|---|---|
| `minimal_with_context` | Highest | ~5% | Models that fit easily |
| `minimal` | High | ~8% | Small MoE (8B or less) |
| `save_dot_with_context_except_mlp` | Medium | ~15% | **Our starting point** |
| `save_dot_except_mlpwi` | Medium | ~20% | Tight memory |
| `save_dot_except_mlp` | Low-Medium | ~25% | Very tight memory |
| `save_qkv_proj` | Low | ~35% | Last resort before offload |
| `qkv_proj_offloaded` | Low | ~30% (+ CPU comm) | Offload-friendly |
| `minimal_offloaded` | Very Low | ~25% (+ CPU) | Maximum training batch |
| `save_out_proj` | Low | ~30% | Alternative to qkv offload |
| `full` | Lowest | ~50% | Absolute minimum memory |

### Our Recommendation

```yaml
# Phase 1: Start conservative
remat_policy: "save_dot_with_context_except_mlp"
# Saves attention dot products, recomputes MLP activations
# ~15% compute overhead, fits comfortably

# Phase 2: If memory allows, reduce remat
remat_policy: "minimal"
# Only ~8% overhead, higher throughput

# Phase 3: If OOM, increase remat
remat_policy: "save_dot_except_mlp"
# ~25% overhead but guarantees fit
```

### Custom Remat Policy (Advanced)

For fine-grained control:

```yaml
remat_policy: "custom"
```

Then set per-layer in MaxText code (`models.py`):
```python
# Save these during forward pass (don't recompute)
# "device" = keep on TPU
# "remat" = discard, recompute in backward
# "offload" = move to CPU host

custom_remat_spec = {
    "attn_output": "device",       # save attention output (expensive to recompute)
    "attn_logits": "remat",        # recompute attention logits
    "query_proj": "remat",         # recompute Q projections
    "key_proj": "remat",           # recompute K projections
    "value_proj": "remat",         # recompute V projections
    "mlpwi": "remat",              # recompute MLP input projections
    "mlpwo": "remat",              # recompute MLP output projections
    "router_logits": "remat",      # recompute routing decisions
    "expert_outputs": "device",    # save expert outputs (expensive to recompute)
}
```

## 5. TPU v4-SPECIFIC OPTIMIZATIONS

### LIBTPU_INIT_ARGS (Environment Variables)

Set these before launching MaxText:

```bash
# Enable data parallel All-Reduce optimization
export LIBTPU_INIT_ARGS="--xla_tpu_enable_data_parallel_all_reduce_opt=true \
  --xla_tpu_spmd_rng_tile_optimization=true \
  --xla_tpu_scoped_vmem_limit_kib=65536 \
  --xla_tpu_enable_async_collective_fusion=true \
  --xla_tpu_enable_ag_backward_pipelining=true \
  --xla_tpu_enable_all_experimental_scheduler_features=true"

# Breakdown:
# data_parallel_all_reduce_opt:  ~5-10% throughput gain
# spmd_rng_tile_optimization:    fixes RNG seeding on v4
# scoped_vmem_limit_kib=65536:   64MB vector memory limit (prevents OOM)
# async_collective_fusion:       overlaps comm with compute
# ag_backward_pipelining:        pipeline All-Gather in backward pass
# experimental_scheduler:        enables XLA scheduler optimizations
```

### NUMA Binding (Required for v4)

```bash
# Before running MaxText, bind process to NUMA node 0
numactl --membind 0 --cpunodebind 0 python3 MaxText/train.py ...

# preflight.sh handles numactl installation on GCE
# For GKE: bake numactl into Docker image
```

### Preflight Checklist

```bash
# 1. Run preflight (DC network optimization)
bash preflight.sh PLATFORM=GCE    # or GKE

# 2. Verify TPU connectivity
python3 -c "import jax; print(jax.device_count()); print(jax.devices())"
# Expected: 32 devices

# 3. Verify NUMA binding
numactl --show
# Expected: policy: default, preferred node: 0

# 4. Quick synthetic data test
python3 MaxText/train.py MaxText/configs/base.yml \
  run_name=synthetic_test \
  dataset_type=synthetic \
  steps=10 \
  per_device_batch_size=1 \
  remat_policy=save_dot_with_context_except_mlp
# Verify: no OOM, stable step time
```

## 6. TRAINING THROUGHPUT ESTIMATES

### Theoretical Throughput

```
TPU v4-32 peak BF16:  ~8.8 PFLOPS
Model active params:    ~4B per forward pass (MoE, not 26B)
FLOPs per token:       ~8B × 2 (forward + backward) = ~16B FLOPs/token
                       × 1.15 (remat overhead) = ~18.4B FLOPs/token

Theoretical max tokens/s:  8.8e15 / 18.4e9 = ~478K tokens/s
Realistic (60% MFU):       ~287K tokens/s

At 1M tokens/step:  ~3.5 seconds/step
At 2M tokens/step:  ~7.0 seconds/step
```

### Expected Wall Clock

| Scenario | Tokens/Step | Step Time | 50K Steps | 100K Steps |
|---|---|---|---|---|
| Conservative | 1M | ~3.5s | ~49 hours | ~97 hours |
| Balanced | 2M | ~7.0s | ~97 hours | ~194 hours |
| Optimized | 4M | ~14s | ~194 hours | ~389 hours |

### Monitoring Metrics

Watch these during training:

```bash
# In MaxText logs, monitor:
# 1. step_time — should stabilize within 100 steps
# 2. tflops_per_device — target >60% of peak (~165 TFLOPS/chip)
# 3. tokens_per_second — target >250K
# 4. learning_rate — should follow cosine schedule
# 5. loss — should decrease monotonically (with MoE noise)

# MoE-specific (from custom logging):
# 6. expert_utilization — std/mean < 15%
# 7. routing_entropy — > 3.39 (for 128 experts)
# 8. token_drop_rate — 0 (dropless mode)
```

## 7. MULTI-POD SCALING (v4-64, v4-128, etc.)

If you need to scale beyond v4-32:

```yaml
# v4-64 (2 pods):
ici_fsdp_parallelism: 32           # FSDP within each pod
dcn_data_parallelism: 2            # data parallelism across pods
dcn_fsdp_parallelism: 1

# v4-128 (4 pods):
ici_fsdp_parallelism: 32
dcn_data_parallelism: 4

# v4-256 (8 pods):
ici_fsdp_parallelism: 32
dcn_data_parallelism: 8
# OR increase expert parallelism:
ici_fsdp_parallelism: 16
dcn_expert_parallelism: 2
dcn_data_parallelism: 8
```

**Warning:** DCN (data center network) has ~10× higher latency than ICI.
Keep gradient accumulation aligned with DCN boundaries to minimize communication.

## 8. TROUBLESHOOTING

### OOM on TPU

1. Increase remat aggressiveness: `save_dot_except_mlp` → `full`
2. Reduce per_device_batch_size: 2 → 1
3. Reduce sequence_length: 8192 → 4096
4. Check `scoped_vmem_limit_kib` — 64MB is safe for v4

### Expert Collapse (all tokens on 2-3 experts)

1. Increase `load_balance_loss_weight`: 0.02 → 0.05
2. Enable `routed_bias: true` (learnable routing bias)
3. Reduce `routed_bias_update_rate`: 0.001 → 0.0001 (slower adaptation)
4. Check `norm_topk_prob: true`

### Slow Step Time (>10s for 1M tokens)

1. Verify NUMA binding: `numactl --show`
2. Check `LIBTPU_INIT_ARGS` — missing flags kill performance
3. Enable profiler for 5 steps: `enable_profiler: true`, `profiler_steps: 5`
4. Analyze in TensorBoard → look for communication bottlenecks

### Checkpoint Saving Too Slow

1. `async_checkpointing: true` (already set)
2. Use GCS output: `base_output_directory: "gs://..."`
3. Increase `checkpoint_period`: 1000 → 5000 (save less frequently)

### JAX Compilation Takes Forever

1. Use AOT compilation: `compile_topology: "v4"`
2. Set `compile_topology_num_replicas: 32` to match pod size
3. Pre-compile once, reuse compiled binary for subsequent runs

## 9. LAUNCH SEQUENCE

```bash
# ===== STEP 0: Environment Setup =====
export LIBTPU_INIT_ARGS="--xla_tpu_enable_data_parallel_all_reduce_opt=true \
  --xla_tpu_spmd_rng_tile_optimization=true \
  --xla_tpu_scoped_vmem_limit_kib=65536 \
  --xla_tpu_enable_async_collective_fusion=true \
  --xla_tpu_enable_ag_backward_pipelining=true"

# ===== STEP 1: Preflight =====
bash preflight.sh PLATFORM=GCE

# ===== STEP 2: Verify TPU =====
python3 -c "import jax; print(f'Devices: {jax.device_count()}')"

# ===== STEP 3: Convert Weights =====
python3 weight_conversion.py \
  --hf_checkpoint /path/to/gemma4-26b-a4b \
  --output_dir /path/to/maxtext_checkpoint

# ===== STEP 4: Synthetic Test =====
python3 MaxText/train.py MaxText/configs/base.yml \
  run_name=gemma4-26b-synthetic \
  dataset_type=synthetic \
  steps=50 \
  config_file=MaxText/configs/gemma4_26b_moe.yml

# ===== STEP 5: Production Training =====
python3 MaxText/train.py MaxText/configs/base.yml \
  run_name=gemma4-26b-prod \
  dataset_type=grain \
  steps=50000 \
  config_file=MaxText/configs/gemma4_26b_moe.yml
```

## 10. TEAM INTEGRATION

```
Victoria (PyTorch Trainer):
  → Produces trained weights in HuggingFace format
  → Output: /path/to/gemma4-26b-a4b/model.safetensors
  → Feeds INTO: weight_conversion.py

Bellucci (Data Pipeline):
  → Produces JSONL training data
  → Convert to Grain/TFRecord format for MaxText
  → Feed into: dataset_path in gemma4_26b_moe.yml

Jadakiss (MaxText/TPU Bridge):
  → Converts HF weights → MaxText/Orbax format
  → Configures TPU v4-32 training
  → Produces: TPU-trained final weights
```

---

*Ah-ha! D-Block. Jadakiss out.* 🔥
