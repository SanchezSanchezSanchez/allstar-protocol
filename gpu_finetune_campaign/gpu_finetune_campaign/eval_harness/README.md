# Gemma 4 Eval Harness

Three-component evaluation system for the Gemma 4 MoE fine-tuning campaign.

## Architecture

```
eval_harness/
├── runner.py         # Checkpoint loading + loss/perplexity computation
├── benchmarks.py     # MMLU + instruction-tuning benchmark suites
├── reports.py        # Before/after comparison report generator
└── __init__.py       # Package exports
```

## Quick Start

```bash
cd gpu_finetune_campaign

# 1. Generate eval data
python scripts/generate_eval_data.py --output data/eval/ --it-samples 100 --mmlu-samples 100

# 2. Evaluate a single checkpoint
python scripts/evaluate.py \
  --checkpoint checkpoints/gemma4-moe/checkpoint-500 \
  --eval-data data/eval/it_eval.jsonl

# 3. Compare baseline vs fine-tuned
python scripts/evaluate.py --compare \
  --baseline-checkpoint checkpoints/gemma4-baseline/ \
  --finetuned-checkpoint checkpoints/gemma4-moe/checkpoint-500 \
  --eval-data data/eval/it_eval.jsonl \
  --output reports/comparison.json

# 4. Run MMLU benchmark
python scripts/evaluate.py \
  --checkpoint checkpoints/gemma4-moe/checkpoint-500 \
  --eval-data data/eval/it_eval.jsonl \
  --benchmark mmlu --benchmark-data data/eval/mmlu_eval.jsonl

# 5. Full eval (loss + all benchmarks)
python scripts/evaluate.py \
  --checkpoint checkpoints/gemma4-moe/checkpoint-500 \
  --eval-data data/eval/it_eval.jsonl \
  --benchmark mmlu --benchmark-data data/eval/mmlu_eval.jsonl \
  --benchmark it --benchmark-data data/eval/it_eval.jsonl
```

## Checkpoint Format

Standard HuggingFace format. The runner auto-detects and loads:

```
checkpoint_dir/
├── model.safetensors       # Model weights (primary)
├── pytorch_model.bin       # Alternative weight format
├── config.json             # Model architecture
├── tokenizer.json          # Tokenizer (SentencePiece/BPE)
├── tokenizer_config.json   # Tokenizer settings
├── special_tokens_map.json # Special token mappings
└── metadata.json           # Optional: {"step": 500, "metrics": {"loss": 1.5}}
```

The runner attempts to load model + tokenizer automatically. If loading fails,
it falls back to standalone mode (n-gram proxy metrics).

## Component Details

### 1. EvalRunner (`runner.py`)

Loads PyTorch checkpoints and computes:
- **Cross-entropy loss** — true CE from forward pass (requires model)
- **Perplexity** — exp(loss)
- **Token accuracy** — argmax prediction vs actual
- **MoE health metrics** — router aux_loss, z_loss (if MoE model)
- **Text generation samples** — qualitative review snippets

```python
from gpu_finetune_campaign.eval_harness import EvalRunner

# Auto-load from HF checkpoint
runner = EvalRunner(checkpoint_path="checkpoints/gemma4-moe/checkpoint-500")

# Run on single dataset
results = runner.run_eval("data/eval/it_eval.jsonl", batch_size=8)

# Run on multiple datasets
results = runner.run_all(
    test_datasets=["data/eval/it_eval.jsonl", "data/eval/mmlu_eval.jsonl"],
    batch_size=8,
)
```

### 2. BenchmarkSuite (`benchmarks.py`)

Two benchmark types:

**MMLU-style Multiple Choice:**
- Log-prob scoring for option tokens (A/B/C/D)
- Accuracy, per-category breakdown, confidence distribution
- Confusion matrix for error analysis

```json
{"question": "What is 2+2?", "choices": {"A": "3", "B": "4", "C": "5", "D": "6"}, "answer": "B", "category": "math"}
```

**Instruction-Tuning Evaluation:**
- Exact Match rate
- Token F1 (precision/recall)
- ROUGE-1, ROUGE-2 (n-gram overlap F1)
- BLEU (1-4 gram with brevity penalty)

```json
{"messages": [{"role": "user", "content": "Explain X"}, {"role": "assistant", "content": "X is..."}]}
```

### 3. ComparisonReport (`reports.py`)

Generates before/after analysis with:
- **Summary metrics** — loss, perplexity, accuracy deltas
- **Per-task comparison** — per-dataset breakdowns
- **Delta analysis** — key improvements, regressions, recommendations
- **Verdict** — PASS/FAIL/INCONCLUSIVE with confidence score
- **Atomic writes** — no partial files on failure
- **Markdown export** — human-readable summary

```python
from gpu_finetune_campaign.eval_harness import ComparisonReport

report = ComparisonReport()
report.add_baseline(baseline_results, label="baseline")
report.add_finetuned(finetuned_results, label="fine-tuned")
report.set_metadata(model="gemma-4-26b", steps=5000)

full = report.generate(output_path="reports/comparison.json")
md = report.to_markdown(full)
```

## Output Format

### Eval Results (JSON)
```json
{
  "loss": 1.8234,
  "perplexity": 6.19,
  "token_accuracy": 0.7812,
  "total_tokens": 15234,
  "total_examples": 100,
  "eval_time_seconds": 45.2,
  "tokens_per_second": 337.0,
  "moe_metrics": {
    "avg_router_aux_loss": 0.012,
    "avg_router_z_loss": 0.003
  },
  "benchmarks": {
    "multiple_choice": {"accuracy": 0.65, ...},
    "instruction_tuning": {"exact_match_rate": 0.25, ...}
  }
}
```

### Comparison Report (JSON)
```json
{
  "verdict": {"verdict": "PASS", "confidence": 0.83},
  "summary": {
    "loss": {"baseline": 2.5, "finetuned": 1.8, "delta": -0.7, "improved": true},
    "perplexity": {"baseline": 12.18, "finetuned": 6.05, "delta": -6.13, "improved": true}
  },
  "delta_analysis": {
    "key_improvements": ["Loss decreased by 28.0% — significant improvement"],
    "regressions": [],
    "recommendations": ["All metrics improved — safe to proceed"]
  }
}
```

## Tests

```bash
pytest tests/test_eval_harness.py -v
```

40+ tests covering:
- JSONL loading (messages, input/output, prompt/completion formats)
- Scoring functions (BLEU, ROUGE, token F1, exact match)
- Multiple choice benchmark (standalone mode)
- Instruction tuning benchmark (standalone mode)
- Comparison report generation (verdict, delta analysis, atomic write)
- Markdown output formatting

## Dependencies

Core deps are in `pyproject.toml`. Eval-specific optional deps in `requirements-eval.txt`:
- `scipy` — statistical analysis
- `tabulate` — CLI table output
- `rich` — formatted CLI output
- `nltk` / `rouge-score` — additional metric validation (optional)
