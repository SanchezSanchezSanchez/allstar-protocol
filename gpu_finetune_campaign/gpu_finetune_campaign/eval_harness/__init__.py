"""Evaluation harness for Gemma 4 MoE fine-tuning campaign.

Components:
  - runner: Checkpoint loading, inference, loss + perplexity computation
  - benchmarks: MMLU-style multiple choice + instruction-tuning evals
  - reports: Baseline vs fine-tuned comparison with per-task metrics

Usage:
  from gpu_finetune_campaign.eval_harness import EvalRunner
  runner = EvalRunner(checkpoint_path, config)
  results = runner.run_all(test_datasets=["eval/test.jsonl"])
"""

from gpu_finetune_campaign.eval_harness.runner import EvalRunner
from gpu_finetune_campaign.eval_harness.benchmarks import BenchmarkSuite
from gpu_finetune_campaign.eval_harness.reports import ComparisonReport, QUALITY_THRESHOLDS

__all__ = ["EvalRunner", "BenchmarkSuite", "ComparisonReport", "QUALITY_THRESHOLDS"]
