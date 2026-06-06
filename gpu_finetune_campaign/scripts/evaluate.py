#!/usr/bin/env python3
"""Post-training evaluation: perplexity, expert utilization, generation quality.

CLI entry point for the eval harness. Supports:
  - Single checkpoint evaluation
  - Baseline vs fine-tuned comparison
  - MMLU-style multiple choice benchmarks
  - Instruction-tuning format evaluation

Usage:
  # Single checkpoint eval
  python scripts/evaluate.py --checkpoint checkpoints/gemma4-moe-lora/checkpoint-500 \
      --eval-data data/test.jsonl

  # Baseline vs fine-tuned comparison
  python scripts/evaluate.py --compare \
      --baseline-checkpoint checkpoints/gemma4-baseline/ \
      --finetuned-checkpoint checkpoints/gemma4-moe-lora/checkpoint-500 \
      --eval-data data/test.jsonl \
      --output reports/comparison.json

  # MMLU benchmark only
  python scripts/evaluate.py --checkpoint checkpoints/gemma4-moe-lora/checkpoint-500 \
      --benchmark mmlu --benchmark-data data/mmlu_test.jsonl

  # Full eval (loss + benchmarks)
  python scripts/evaluate.py --checkpoint checkpoints/gemma4-moe-lora/checkpoint-500 \
      --eval-data data/test.jsonl \
      --benchmark mmlu --benchmark-data data/mmlu_test.jsonl \
      --benchmark it --benchmark-data data/it_test.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpu_finetune_campaign.eval_harness.runner import EvalRunner
from gpu_finetune_campaign.eval_harness.benchmarks import BenchmarkSuite
from gpu_finetune_campaign.eval_harness.reports import ComparisonReport


def load_config(config_path: str) -> dict:
    """Load training config."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_moe_config(config: dict) -> dict:
    """Extract MoE config from training config."""
    moe = config.get("moe", {})
    return {
        "num_experts": config.get("model", {}).get("num_experts", 128)
        + config.get("model", {}).get("num_shared_experts", 1),
        "top_k": config.get("model", {}).get("top_k_experts", 8),
        "router_aux_loss_coef": moe.get("router_aux_loss_coef", 0.001),
        "router_z_loss_coefficient": moe.get("router_z_loss_coefficient", 0.001),
        "output_router_logits": moe.get("output_router_logits", True),
    }


def evaluate_checkpoint(
    checkpoint_path: str,
    config_path: str,
    eval_data_path: str,
    batch_size: int = 8,
    max_samples: int = None,
    benchmarks: list = None,
    benchmark_data: dict = None,
):
    """Evaluate a single checkpoint."""
    config = load_config(config_path)
    moe_config = get_moe_config(config)

    print(f"[EVAL] Checkpoint: {checkpoint_path}")
    print(f"[EVAL] Config: {config_path}")
    print(f"[EVAL] Eval data: {eval_data_path}")
    print(f"[EVAL] Batch size: {batch_size}")

    # Initialize runner (standalone mode — no model loaded)
    runner = EvalRunner(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        moe_config=moe_config,
    )

    # Run loss/perplexity eval
    print("\n[EVAL] Running loss/perplexity evaluation...")
    results = runner.run_eval(
        eval_data_path,
        batch_size=batch_size,
        max_samples=max_samples,
    )

    # Run benchmarks if requested
    if benchmarks:
        print("[EVAL] Running benchmarks...")
        suite = BenchmarkSuite(moe_config=moe_config)
        benchmark_results = {}

        for bench_type in benchmarks:
            data_path = benchmark_data.get(bench_type)
            if data_path:
                print(f"[EVAL]   Running {bench_type} benchmark...")
                if bench_type == "mmlu":
                    benchmark_results["multiple_choice"] = suite.run_multiple_choice(
                        data_path, max_samples=max_samples
                    )
                elif bench_type == "it":
                    benchmark_results["instruction_tuning"] = (
                        suite.run_instruction_tuning(data_path, max_samples=max_samples)
                    )

        results["benchmarks"] = benchmark_results

    # Print summary
    print(f"\n{'=' * 60}")
    print(f"EVALUATION SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Loss:          {results.get('loss', 'N/A')}")
    print(f"  Perplexity:    {results.get('perplexity', 'N/A')}")
    print(f"  Token Acc:     {results.get('token_accuracy', 'N/A')}")
    print(f"  Examples:      {results.get('total_examples', 'N/A')}")
    print(f"  Time:          {results.get('eval_time_seconds', 0):.1f}s")

    if "benchmarks" in results:
        for name, bench_result in results["benchmarks"].items():
            if "accuracy" in bench_result:
                print(f"  {name} Acc:  {bench_result['accuracy']:.4f}")
            if "exact_match_rate" in bench_result:
                print(f"  {name} EM:   {bench_result['exact_match_rate']:.4f}")
            if "avg_token_f1" in bench_result:
                print(f"  {name} F1:   {bench_result['avg_token_f1']:.4f}")

    return results


def compare_checkpoints(
    baseline_path: str,
    finetuned_path: str,
    config_path: str,
    eval_data_path: str,
    output_path: str,
    batch_size: int = 8,
    max_samples: int = None,
):
    """Compare baseline vs fine-tuned checkpoint."""
    config = load_config(config_path)
    moe_config = get_moe_config(config)

    print(f"[COMPARE] Baseline:    {baseline_path}")
    print(f"[COMPARE] Fine-tuned:  {finetuned_path}")
    print(f"[COMPARE] Eval data:   {eval_data_path}")

    # Evaluate baseline
    print("\n[COMPARE] Evaluating baseline...")
    baseline_runner = EvalRunner(
        checkpoint_path=baseline_path,
        config_path=config_path,
        moe_config=moe_config,
    )
    baseline_results = baseline_runner.run_eval(
        eval_data_path,
        batch_size=batch_size,
        max_samples=max_samples,
    )

    # Evaluate fine-tuned
    print("\n[COMPARE] Evaluating fine-tuned...")
    finetuned_runner = EvalRunner(
        checkpoint_path=finetuned_path,
        config_path=config_path,
        moe_config=moe_config,
    )
    finetuned_results = finetuned_runner.run_eval(
        eval_data_path,
        batch_size=batch_size,
        max_samples=max_samples,
    )

    # Generate comparison report
    report = ComparisonReport()
    report.add_baseline(baseline_results, label="baseline")
    report.add_finetuned(finetuned_results, label="fine-tuned")
    report.set_metadata(
        model=config.get("model", {}).get("name", "unknown"),
        training_steps=config.get("training", {}).get("max_steps", "unknown"),
    )

    full_report = report.generate(
        output_path=output_path,
        include_per_task=True,
    )

    # Print summary
    verdict = full_report.get("verdict", {})
    print(f"\n{'=' * 60}")
    print(f"COMPARISON VERDICT: {verdict.get('verdict', 'N/A')}")
    print(f"{'=' * 60}")

    summary = full_report.get("summary", {})
    for key, val in summary.items():
        if isinstance(val, dict) and "baseline" in val:
            status = "+" if val.get("improved") else "-"
            print(f"  [{status}] {key}: {val['baseline']} → {val['finetuned']} "
                  f"(delta: {val.get('delta', 'N/A')})")

    print(f"\n[COMPARE] Report written to: {output_path}")

    # Also write markdown version
    markdown_path = output_path.replace(".json", ".md")
    md_content = report.to_markdown(full_report)
    with open(markdown_path, "w") as f:
        f.write(md_content)
    print(f"[COMPARE] Markdown written to: {markdown_path}")

    return full_report


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained model")
    parser.add_argument(
        "--checkpoint",
        help="Checkpoint directory (contains model.safetensors)",
    )
    parser.add_argument(
        "--config",
        default="configs/training_config.yaml",
        help="Training config path",
    )
    parser.add_argument("--eval-data", help="Eval data JSONL path")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--samples", type=int, default=None, help="Max samples to eval")

    # Comparison mode
    parser.add_argument("--compare", action="store_true", help="Compare baseline vs fine-tuned")
    parser.add_argument("--baseline-checkpoint", help="Baseline checkpoint path")
    parser.add_argument("--finetuned-checkpoint", help="Fine-tuned checkpoint path")
    parser.add_argument("--output", default="reports/comparison.json", help="Output report path")

    # Benchmark mode
    parser.add_argument(
        "--benchmark",
        action="append",
        choices=["mmlu", "it"],
        help="Run specific benchmark (can specify multiple)",
    )
    parser.add_argument("--benchmark-data", action="append", help="Benchmark data JSONL paths")

    args = parser.parse_args()

    if args.compare:
        if not all([args.baseline_checkpoint, args.finetuned_checkpoint, args.eval_data]):
            parser.error(
                "--compare requires --baseline-checkpoint, --finetuned-checkpoint, --eval-data"
            )
        compare_checkpoints(
            baseline_path=args.baseline_checkpoint,
            finetuned_path=args.finetuned_checkpoint,
            config_path=args.config,
            eval_data_path=args.eval_data,
            output_path=args.output,
            batch_size=args.batch_size,
            max_samples=args.samples,
        )
    elif args.checkpoint:
        if not args.eval_data:
            parser.error("--checkpoint requires --eval-data")

        # Parse benchmark data mapping
        benchmark_data = {}
        if args.benchmark and args.benchmark_data:
            for i, bench_type in enumerate(args.benchmark):
                if i < len(args.benchmark_data):
                    benchmark_data[bench_type] = args.benchmark_data[i]

        results = evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            config_path=args.config,
            eval_data_path=args.eval_data,
            batch_size=args.batch_size,
            max_samples=args.samples,
            benchmarks=args.benchmark,
            benchmark_data=benchmark_data,
        )

        # Save results
        output_path = Path("reports") / f"eval_checkpoint_{args.checkpoint.split('/')[-1]}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n[EVAL] Full results saved to: {output_path}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
