# CHECKPOINT CONTRACT — PyTorch → MaxText Bridge

**SEAM:** Victoria (PyTorch) ↔ Qwen (MaxText/JAX)
**Status:** PyTorch export pipeline verified, Flax model class pending

---

## 1. INPUT FORMAT — What Victoria Produces

### Directory Structure
```
checkpoints/gemma4-moe-lora/checkpoint-{N}/
├── model.safetensors          # All tensors in FP32 safetensors
├── model_mapping.json          # Tensor name mapping (PyTorch → Flax)
├── training_state.json         # Step count, optimizer state (if resumed)
└── tokenizer/                  # HuggingFace tokenizer files
```

### model.safetensors
- **Format:** safetensors (FP32, deterministic)
- **Contains:** Full model state dict
- **LoRA tensors:** Included with `lora_` prefix in tensor names
- **Key format:** HuggingFace convention (`model.layers.{i}.XXX`)

### model_mapping.json
```json
{
  "mapping": {
    "model.embed_tokens.weight": "embedder.input_emb",
    "model.layers.0.self_attn.q_proj.weight": "transformer.layer_0.attention.query.kernel",
    "model.layers.0.mlp.gate.weight": "transformer.layer_0.mlp.router.kernel"
  },
  "unmapped": ["some.unknown.tensor"],
  "total_tensors": 1247,
  "mapped_tensors": 1240,
  "unmapped_tensors": 7
}
```

### training_state.json
```json
{
  "step": 500,
  "global_step": 500,
  "epoch": 0,
  "learning_rate": 1.8e-4,
  "eval_loss": 1.234
}
```

---

## 2. OUTPUT FORMAT — What Qwen Produces for MaxText

### Orbax Checkpoint Directory
```
gs://carnal-forge-outputs/converted_weights/gemma4-moe-lora-alpha/
├── _METADATA                       # Orbax metadata
├── default/                        # Sharded checkpoint (if distributed)
│   ├── checkpoint
│   └── ...
└── orbax_checkpoint                # Single-device checkpoint
    ├── checkpoint
    └── ...
```

### MaxText Config Override
```yaml
# In maxtext_config.yaml
load_parameters_path: "gs://carnal-forge-outputs/converted_weights/gemma4-moe-lora-alpha/"
enable_checkpointing: true
```

---

## 3. CONVERSION PIPELINE

```
[Victoria]                    [Qwen]
PyTorch state dict  →  safetensors + mapping.json  →  Flax params  →  Orbax checkpoint
     (GPU)                       (disk)                (JAX)            (MaxText)
```

### Step 1: Export (Victoria — DONE)
```python
from gpu_finetune_campaign.models.weight_conversion import export_for_conversion
mapping = export_for_conversion(model, "checkpoint/model.safetensors")
# Outputs: model.safetensors + model_mapping.json
```

### Step 2: Convert to Flax (Qwen — TODO)
```python
# Load safetensors
from safetensors import safe_open
with safe_open("checkpoint/model.safetensors", framework="np") as f:
    pt_tensors = {k: f.get_tensor(k) for k in f.keys()}

# Map names using mapping.json
with open("checkpoint/model_mapping.json") as f:
    mapping = json.load(f)["mapping"]

flax_params = {}
for pt_key, flax_key in mapping.items():
    arr = pt_tensors[pt_key]
    # Transpose 2D weights: PyTorch [out, in] → JAX [in, out]
    if arr.ndim == 2:
        arr = arr.T
    flax_params[flax_key] = arr
```

### Step 3: Save as Orbax (Qwen — TODO)
```python
import orbax.checkpoint as ocp

checkpointer = ocp.PyTreeCheckpointer()
checkpointer.save("orbax_checkpoint/", pytree=flax_params)
```

### Step 4: Verify (Both — TODO)
```python
# Run same input through both models
# Compare logits: max_diff < 1e-3
```

---

## 4. TENSOR NAMING REFERENCE

### PyTorch (HuggingFace) → Flax (MaxText)

| PyTorch Key Pattern | Flax Key Pattern |
|---|---|
| `model.embed_tokens.weight` | `embedder.input_emb` |
| `model.norm.weight` | `final_norm.scale` |
| `lm_head.weight` | `lm_head.kernel` |
| `model.layers.{i}.self_attn.q_proj.weight` | `transformer.layer_{i}.attention.query.kernel` |
| `model.layers.{i}.self_attn.k_proj.weight` | `transformer.layer_{i}.attention.key.kernel` |
| `model.layers.{i}.self_attn.v_proj.weight` | `transformer.layer_{i}.attention.value.kernel` |
| `model.layers.{i}.self_attn.o_proj.weight` | `transformer.layer_{i}.attention.out.kernel` |
| `model.layers.{i}.input_layernorm.weight` | `transformer.layer_{i}.pre_attention_norm.scale` |
| `model.layers.{i}.post_attention_layernorm.weight` | `transformer.layer_{i}.post_attention_norm.scale` |
| `model.layers.{i}.post_feedforward_layernorm.weight` | `transformer.layer_{i}.post_ffn_norm.scale` |
| `model.layers.{i}.mlp.gate.weight` | `transformer.layer_{i}.mlp.router.kernel` |
| `model.layers.{i}.mlp.gate.bias` | `transformer.layer_{i}.mlp.router.bias` |
| `model.layers.{i}.mlp.shared_expert.gate_proj.weight` | `transformer.layer_{i}.mlp.shared_expert.gate.kernel` |
| `model.layers.{i}.mlp.shared_expert.up_proj.weight` | `transformer.layer_{i}.mlp.shared_expert.up.kernel` |
| `model.layers.{i}.mlp.shared_expert.down_proj.weight` | `transformer.layer_{i}.mlp.shared_expert.down.kernel` |
| `model.layers.{i}.mlp.experts.{e}.gate_proj.weight` | `transformer.layer_{i}.mlp.experts.{e}.gate.kernel` |
| `model.layers.{i}.mlp.experts.{e}.up_proj.weight` | `transformer.layer_{i}.mlp.experts.{e}.up.kernel` |
| `model.layers.{i}.mlp.experts.{e}.down_proj.weight` | `transformer.layer_{i}.mlp.experts.{e}.down.kernel` |

### Notes
- All 2D weight matrices must be transposed during conversion (PyTorch `[out, in]` → JAX `[in, out]`)
- LoRA tensors keep their original names (prefixed with `lora_`)
- Embedding weights are NOT transposed (they're looked up, not matrix-multiplied)
- Layer norm scales are 1D arrays — no transpose needed

---

## 5. TEST STATUS

| Test | Status |
|---|---|
| Tensor name mapping | ✅ 9/9 passed |
| Export creates safetensors + mapping.json | ✅ |
| Mapping file structure valid | ✅ |
| FP32 conversion | ✅ |
| LoRA exclusion | ✅ |
| Tensor count consistency | ✅ |
| Round-trip load (numpy) | ✅ |
| Flax model class | ⏳ Pending |
| Logit comparison verify | ⏳ Pending |
| Orbax export | ⏳ Pending |

---

## 6. DEPENDENCIES

### Victoria's Side (PyTorch)
- `torch`, `safetensors`, `transformers`
- Export pipeline: `weight_conversion.py` ✅
- Model wrapper: `gemma_wrapper.py` ✅
- Tests: `test_weight_conversion.py` ✅ (14/14)

### Qwen's Side (MaxText/JAX)
- `jax`, `flax`, `orbax-checkpoint`
- Flax Gemma 4 MoE model class (TODO)
- Orbax checkpoint export (TODO)
- MaxText config integration (TODO)

---

*Contract v1.0 | Victoria ↔ Qwen | SEAM checkpoint format*
