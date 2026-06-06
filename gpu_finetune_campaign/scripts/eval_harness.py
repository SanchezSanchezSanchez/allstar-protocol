#!/usr/bin/env python3
"""Eval harness — baseline vs finetuned checkpoint comparison via exact match accuracy.

Usage:
    python eval_harness.py \
        --baseline checkpoints/baseline/ \
        --finetuned checkpoints/finetuned/ \
        --test-data tests/eval.jsonl \
        [--max-samples 100] \
        [--max-new-tokens 128] \
        [--temperature 0.0] \
        [--output report.json]

Input JSONL format (same as Victoria's training pipeline):
    {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}

Scoring:
    - Strip last assistant turn as expected output
    - Feed all preceding messages as prompt
    - Generate response from both models
    - Exact match accuracy: generated vs expected (normalized)

Deps: stdlib + torch + safetensors + transformers (for loading HF-format checkpoints)
"""

import argparse
import json
import sys
import time
import re
import os
from pathlib import Path
from typing import Optional


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare baseline vs finetuned checkpoints via exact match accuracy"
    )
    parser.add_argument(
        "--baseline",
        required=True,
        help="Path to baseline checkpoint directory (contains safetensors + tokenizer/)",
    )
    parser.add_argument(
        "--finetuned",
        required=True,
        help="Path to finetuned checkpoint directory (contains safetensors + tokenizer/)",
    )
    parser.add_argument(
        "--test-data",
        required=True,
        help="Path to JSONL test data file (messages format)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Max samples to evaluate (default: all)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Max tokens to generate per sample (default: 128)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0.0 = greedy, default: 0.0)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output report path (default: stdout JSON)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device override (cuda/cpu/mps). Auto-detected if not set.",
    )
    return parser.parse_args()


# ─── Data Loading ───────────────────────────────────────────────────────────


def load_test_data(jsonl_path: str, max_samples: Optional[int] = None) -> list[dict]:
    """Load JSONL test data in messages format.

    Each line: {"messages": [{"role": "user", "content": "..."}, ...]}

    Returns list of dicts with:
        - prompt: text before the last assistant response
        - expected: the last assistant response content
        - raw: original line for reference
    """
    samples = []
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Test data not found: {jsonl_path}")

    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[WARN] Skipping line {line_num}: invalid JSON — {e}", file=sys.stderr)
                continue

            messages = record.get("messages", [])
            if not messages:
                print(f"[WARN] Skipping line {line_num}: no messages", file=sys.stderr)
                continue

            # Find last assistant message
            assistant_turns = [
                i for i, m in enumerate(messages) if m.get("role") == "assistant"
            ]
            if not assistant_turns:
                print(f"[WARN] Skipping line {line_num}: no assistant response", file=sys.stderr)
                continue

            last_assistant_idx = assistant_turns[-1]
            expected = messages[last_assistant_idx].get("content", "").strip()

            # Build prompt from everything before the last assistant turn
            prompt_messages = messages[:last_assistant_idx]
            prompt = _format_messages(prompt_messages)

            samples.append({
                "prompt": prompt,
                "expected": expected,
                "raw": record,
                "line_num": line_num,
            })

            if max_samples and len(samples) >= max_samples:
                break

    if not samples:
        raise ValueError(f"No valid samples found in {jsonl_path}")

    print(f"[DATA] Loaded {len(samples)} samples from {jsonl_path}", file=sys.stderr)
    return samples


def _format_messages(messages: list[dict]) -> str:
    """Format a list of message dicts into a single prompt string.

    Uses a simple chat template format. If the tokenizer has a chat template,
    it will be applied during tokenization instead.
    """
    parts = []
    for msg in messages:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        parts.append(f"<|{role}|>\n{content}")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)


# ─── Model Loading ──────────────────────────────────────────────────────────


def resolve_device(override: Optional[str] = None) -> str:
    """Resolve the device to use for inference."""
    import torch

    if override:
        return override

    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model_and_tokenizer(checkpoint_dir: str, device: str):
    """Load a checkpoint directory's model and tokenizer.

    Expects:
        checkpoint_dir/
        ├── model.safetensors (or model-00001-of-0000N.safetensors for sharded)
        ├── config.json
        ├── tokenizer/ or tokenizer.json
        └── generation_config.json (optional)

    Uses transformers for loading since checkpoints are in HF format.
    safetensors is used under the hood for weight loading.
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    ckpt_path = Path(checkpoint_dir)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_dir}")

    # Determine if this's a sharded checkpoint or single file
    safetensors_files = list(ckpt_path.glob("*.safetensors"))
    config_file = ckpt_path / "config.json"

    if not safetensors_files:
        # Check if there's a HF-format checkpoint in subdirs
        # Could be a full HF model dir with model.safetensors.index.json
        index_file = ckpt_path / "model.safetensors.index.json"
        if not config_file.exists():
            raise FileNotFoundError(
                f"No config.json or safetensors found in {checkpoint_dir}"
            )

    print(f"[MODEL] Loading checkpoint: {checkpoint_dir}", file=sys.stderr)
    start = time.time()

    # Load tokenizer — prefer the tokenizer/ subdir if present
    tokenizer_dir = ckpt_path / "tokenizer"
    if tokenizer_dir.exists():
        tokenizer_path = str(tokenizer_dir)
    else:
        tokenizer_path = str(ckpt_path)

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        trust_remote_code=False,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    dtype = torch.float16 if device == "cuda" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        str(ckpt_path),
        torch_dtype=dtype,
        device_map=device if device == "cuda" else "cpu",
        trust_remote_code=False,
        safetensors=True,  # Force safetensors loading
    )
    model.eval()

    # Move to device if not CUDA (device_map="auto" handles CUDA)
    if device != "cuda":
        model = model.to(device)

    elapsed = time.time() - start
    param_count = sum(p.numel() for p in model.parameters())
    print(
        f"[MODEL] Loaded {param_count:,} params in {elapsed:.1f}s | device={device}",
        file=sys.stderr,
    )

    return model, tokenizer


# ─── Inference ──────────────────────────────────────────────────────────────


def generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
) -> str:
    """Generate text from a prompt using the model.

    Returns the generated text (decoded, stripped).
    """
    import torch

    # Tokenize
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=4096,
    )
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids))

    # Generate
    with torch.no_grad():
        do_sample = temperature > 0.0
        gen_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "temperature": temperature if do_sample else 1.0,
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        }

        outputs = model.generate(**gen_kwargs)

    # Decode only the generated tokens (exclude input)
    generated_ids = outputs[0][input_ids.shape[1]:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return generated_text.strip()


# ─── Scoring ────────────────────────────────────────────────────────────────


def normalize_text(text: str) -> str:
    """Normalize text for exact match comparison.

    - Lowercase
    - Strip leading/trailing whitespace
    - Collapse internal whitespace
    - Remove trailing punctuation for fuzzy matching
    """
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = text.rstrip(".,;:!?")
    return text


def exact_match(generated: str, expected: str) -> bool:
    """Check exact match after normalization."""
    return normalize_text(generated) == normalize_text(expected)


def score_dataset(
    model,
    tokenizer,
    samples: list[dict],
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    label: str = "model",
) -> dict:
    """Score a model on the dataset.

    Returns:
        {
            "label": str,
            "total": int,
            "matches": int,
            "accuracy": float,
            "per_sample": [{"line_num": int, "expected": str, "generated": str, "match": bool}],
            "elapsed_seconds": float,
        }
    """
    total = len(samples)
    matches = 0
    per_sample = []
    start = time.time()

    for i, sample in enumerate(samples):
        generated = generate(
            model, tokenizer, sample["prompt"],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        match = exact_match(generated, sample["expected"])
        if match:
            matches += 1

        per_sample.append({
            "line_num": sample["line_num"],
            "expected": sample["expected"][:200],  # Truncate for report readability
            "generated": generated[:200],
            "match": match,
        })

        # Progress indicator
        if (i + 1) % 10 == 0 or (i + 1) == total:
            current_acc = matches / (i + 1)
            print(
                f"[{label}] {i + 1}/{total} | accuracy={current_acc:.2%}",
                file=sys.stderr,
            )

    elapsed = time.time() - start

    return {
        "label": label,
        "total": total,
        "matches": matches,
        "accuracy": matches / total if total > 0 else 0.0,
        "per_sample": per_sample,
        "elapsed_seconds": round(elapsed, 2),
    }


# ─── Report Generation ──────────────────────────────────────────────────────


def build_comparison_report(baseline_results: dict, finetuned_results: dict) -> dict:
    """Build a comparison report between two model evaluations."""
    baseline_acc = baseline_results["accuracy"]
    finetuned_acc = finetuned_results["accuracy"]
    delta = finetuned_acc - baseline_acc

    # Per-sample comparison
    mismatches = []
    improvements = []
    regressions = []

    for b_sample, f_sample in zip(
        baseline_results["per_sample"], finetuned_results["per_sample"]
    ):
        if b_sample["line_num"] != f_sample["line_num"]:
            continue  # Shouldn't happen, but safety check

        line_num = b_sample["line_num"]
        b_match = b_sample["match"]
        f_match = f_sample["match"]

        if not b_match and f_match:
            improvements.append(line_num)
        elif b_match and not f_match:
            regressions.append(line_num)
        elif not b_match and not f_match:
            mismatches.append(line_num)

    report = {
        "summary": {
            "baseline_accuracy": round(baseline_acc, 4),
            "finetuned_accuracy": round(finetuned_acc, 4),
            "delta": round(delta, 4),
            "delta_pct": round(delta * 100, 2),
            "verdict": "improved" if delta > 0 else ("regressed" if delta < 0 else "unchanged"),
        },
        "baseline": {
            "accuracy": round(baseline_acc, 4),
            "matches": baseline_results["matches"],
            "total": baseline_results["total"],
            "elapsed_seconds": baseline_results["elapsed_seconds"],
        },
        "finetuned": {
            "accuracy": round(finetuned_acc, 4),
            "matches": finetuned_results["matches"],
            "total": finetuned_results["total"],
            "elapsed_seconds": finetuned_results["elapsed_seconds"],
        },
        "analysis": {
            "improvements": len(improvements),
            "regressions": len(regressions),
            "still_wrong": len(mismatches),
            "improved_lines": improvements[:20],  # First 20 for readability
            "regressed_lines": regressions[:20],
        },
        "per_sample_comparison": [
            {
                "line_num": b_sample["line_num"],
                "baseline_match": b_sample["match"],
                "finetuned_match": f_sample["match"],
                "expected": b_sample["expected"],
                "baseline_generated": b_sample["generated"],
                "finetuned_generated": f_sample["generated"],
            }
            for b_sample, f_sample in zip(
                baseline_results["per_sample"], finetuned_results["per_sample"]
            )
        ],
    }

    return report


def print_summary(report: dict):
    """Print a human-readable summary to stderr."""
    s = report["summary"]
    b = report["baseline"]
    f = report["finetuned"]
    a = report["analysis"]

    print("\n" + "=" * 60, file=sys.stderr)
    print("EVAL HARNESS — COMPARISON REPORT", file=sys.stderr)
    print("=" * 60, file=sys.stderr)
    print(f"  Baseline:    {b['matches']}/{b['total']} = {b['accuracy']:.2%} ({b['elapsed_seconds']}s)", file=sys.stderr)
    print(f"  Finetuned:   {f['matches']}/{f['total']} = {f['accuracy']:.2%} ({f['elapsed_seconds']}s)", file=sys.stderr)
    print(f"  Delta:       {s['delta']:+.2%} ({s['delta_pct']:+.2f}pp)", file=sys.stderr)
    print(f"  Verdict:     {s['verdict'].upper()}", file=sys.stderr)
    print("-" * 60, file=sys.stderr)
    print(f"  Improved:    {a['improvements']} samples", file=sys.stderr)
    print(f"  Regressed:   {a['regressions']} samples", file=sys.stderr)
    print(f"  Still wrong: {a['still_wrong']} samples", file=sys.stderr)
    print("=" * 60, file=sys.stderr)


# ─── Main ───────────────────────────────────────────────────────────────────


def main():
    args = parse_args()

    # Resolve device
    device = resolve_device(args.device)
    print(f"[HARNESS] Device: {device}", file=sys.stderr)

    # Load test data
    samples = load_test_data(args.test_data, max_samples=args.max_samples)

    # Load models
    print(f"[HARNESS] Loading baseline model...", file=sys.stderr)
    baseline_model, baseline_tokenizer = load_model_and_tokenizer(
        args.baseline, device
    )

    print(f"[HARNESS] Loading finetuned model...", file=sys.stderr)
    finetuned_model, finetuned_tokenizer = load_model_and_tokenizer(
        args.finetuned, device
    )

    # Evaluate baseline
    print(f"\n[HARNESS] Evaluating baseline...", file=sys.stderr)
    baseline_results = score_dataset(
        baseline_model, baseline_tokenizer, samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        label="baseline",
    )

    # Evaluate finetuned
    print(f"\n[HARNESS] Evaluating finetuned...", file=sys.stderr)
    finetuned_results = score_dataset(
        finetuned_model, finetuned_tokenizer, samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        label="finetuned",
    )

    # Build comparison report
    report = build_comparison_report(baseline_results, finetuned_results)

    # Print summary
    print_summary(report)

    # Output full report
    report_json = json.dumps(report, indent=2, ensure_ascii=False)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report_json, encoding="utf-8")
        print(f"\n[REPORT] Written to {args.output}", file=sys.stderr)
    else:
        print("\n" + report_json)

    # Exit code reflects verdict
    if report["summary"]["verdict"] == "regressed":
        sys.exit(2)
    elif report["summary"]["verdict"] == "unchanged":
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
