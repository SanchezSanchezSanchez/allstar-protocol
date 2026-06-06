# Instruction-Tuning TFRecord Schema

## Overview

Standard TFRecord schema for instruction-tuning Gemma 4 26B A4B on MaxText/TPU.
Produced by `scripts/jsonl_to_tfrecord.py`, consumed by MaxText's Grain input pipeline.

## Input Format (JSONL)

Each line is a JSON object. Three formats supported:

```json
// Chat/multi-turn format
{"messages": [
  {"role": "user", "content": "Explain quantum computing."},
  {"role": "assistant", "content": "Quantum computing uses qubits..."}
]}

// Simple input/output format
{"input": "Explain quantum computing.", "output": "Quantum computing uses qubits..."}

// Prompt/completion format
{"prompt": "Explain quantum computing.", "completion": "Quantum computing uses qubits..."}
```

## Output Format (TFRecord)

Each TFRecord example is a `tf.train.Example` protobuf with these features:

| Feature        | Type       | Shape      | Description                                      |
|---------------|------------|------------|--------------------------------------------------|
| `inputs`      | int64_list | [seq_len]  | Token IDs for full sequence (prompt + response)  |
| `targets`     | int64_list | [seq_len]  | Label IDs (-100 for prompt, token ID for response)|
| `loss_masks`  | float_list | [seq_len]  | 1.0 where loss computed, 0.0 where ignored       |

### Causal Language Modeling Convention

For instruction-tuning without packing:

- **inputs**: Full tokenized sequence including prompt tokens, response tokens, and optional padding
- **targets**: Same as inputs where loss should be computed, -100 for prompt/padding positions
- **loss_masks**: 1.0 for response tokens (loss computed), 0.0 for prompt and padding tokens

### Padding

- Sequences shorter than `max_length` are padded with token ID 0
- Padding positions in targets are set to -100
- Padding positions in loss_masks are set to 0.0
- All examples in a shard have fixed length = `max_length`

### Loss Masking Strategy

```
Position:   [0 ... prompt_len-1] [prompt_len ... response_end-1] [response_end ... max_length-1]
inputs:     [prompt tokens]       [response tokens]                [0, 0, 0, ...]
targets:    [-100, -100, ...]     [response token IDs]             [-100, -100, ...]
loss_masks: [0.0, 0.0, ...]       [1.0, 1.0, ...]                  [0.0, 0.0, ...]
```

Loss is computed **only** on assistant response tokens.

## Tokenization

- **Tokenizer**: `google/gemma-4-26b-it` (or compatible)
- **Template**: Gemma 4 chat template
  ```
  <start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n{assistant}<end_of_turn>\n
  ```
- **No special tokens added** (Gemma handles them internally)
- **Truncation**: Sequences exceeding `max_length` are skipped

## File Naming Convention

```
{prefix}-{shard_idx:05d}-of-{num_shards:05d}.tfrecord
```

Example: `train-00000-of-00004.tfrecord`

## Manifest

Each conversion produces a `manifest.json` in the output directory:

```json
{
  "input_file": "data/train.jsonl",
  "tokenizer": "google/gemma-4-26b-it",
  "max_length": 2048,
  "num_shards": 4,
  "total_examples": 10000,
  "total_skipped": 23,
  "total_errors": 2,
  "shard_prefix": "train",
  "output_dir": "data/tfrecords/",
  "validation": { ... }
}
```

## Validation Checklist

After conversion, verify:
1. `total_examples` matches expected count (minus skipped/errors)
2. All shards have consistent `max_length`
3. First shard validates with `validate_tfrecord_file()`
4. Loss masks sum to reasonable values (>0 for response positions)
5. No token IDs exceed vocabulary size (256128 for Gemma 4)

## MaxText Integration

In `maxtext_config.yaml`:
```yaml
dataset_path: "data/tfrecords/train-*.tfrecord"
dataset_type: "tfrecord"
max_target_length: 2048
```
