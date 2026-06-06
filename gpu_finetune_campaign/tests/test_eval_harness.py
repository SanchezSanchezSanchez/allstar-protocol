"""Tests for the eval harness: runner, benchmarks, and reports.

These tests verify the eval harness works correctly without requiring
a loaded model (standalone mode). They cover:
  - JSONL data loading and format detection
  - Scoring functions (BLEU, ROUGE, token F1, exact match)
  - Multiple choice benchmark standalone mode
  - Comparison report generation
  - Atomic file writing
  - Verdict computation

Run: pytest tests/test_eval_harness.py -v
"""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Ensure the campaign package is importable
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpu_finetune_campaign.eval_harness.runner import EvalRunner
from gpu_finetune_campaign.eval_harness.benchmarks import BenchmarkSuite
from gpu_finetune_campaign.eval_harness.reports import ComparisonReport


# ─── Fixtures ────────────────────────────────────────────────────────

SAMPLE_INSTRUCTION_DATA = [
    {
        "messages": [
            {"role": "user", "content": "What is Python?"},
            {"role": "assistant", "content": "Python is a high-level programming language."},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "2+2 equals 4."},
        ]
    },
    {
        "input": "Define HTTP.",
        "output": "HTTP is the Hypertext Transfer Protocol used for web communication.",
    },
    {
        "prompt": "What is SQL?",
        "completion": "SQL is Structured Query Language for database operations.",
    },
]

SAMPLE_MC_DATA = [
    {
        "question": "What is 2+2?",
        "choices": {"A": "3", "B": "4", "C": "5", "D": "6"},
        "answer": "B",
        "category": "math",
    },
    {
        "question": "What color is the sky?",
        "choices": {"A": "Green", "B": "Blue", "C": "Red", "D": "Yellow"},
        "answer": "B",
        "category": "science",
    },
    {
        "question": "Capital of France?",
        "choices": {"A": "London", "B": "Berlin", "C": "Paris", "D": "Rome"},
        "answer": "C",
        "category": "geography",
    },
]


@pytest.fixture
def instruction_data_file(tmp_path):
    """Create a temporary JSONL file with instruction data."""
    path = tmp_path / "eval.jsonl"
    with open(path, "w") as f:
        for ex in SAMPLE_INSTRUCTION_DATA:
            f.write(json.dumps(ex) + "\n")
    return str(path)


@pytest.fixture
def mc_data_file(tmp_path):
    """Create a temporary JSONL file with multiple choice data."""
    path = tmp_path / "mmlu.jsonl"
    with open(path, "w") as f:
        for ex in SAMPLE_MC_DATA:
            f.write(json.dumps(ex) + "\n")
    return str(path)


@pytest.fixture
def runner(tmp_path):
    """Create an EvalRunner in standalone mode (no model)."""
    ckpt_dir = tmp_path / "checkpoint-0"
    ckpt_dir.mkdir()
    (ckpt_dir / "metadata.json").write_text(
        json.dumps({"step": 0, "metrics": {"loss": 2.5}})
    )
    return EvalRunner(checkpoint_path=str(ckpt_dir))


@pytest.fixture
def suite():
    """Create a BenchmarkSuite in standalone mode."""
    return BenchmarkSuite()


# ─── Test: EvalRunner ────────────────────────────────────────────────

class TestEvalRunner:
    def test_load_jsonl_messages_format(self, instruction_data_file):
        """Test loading JSONL with messages format."""
        runner = EvalRunner(checkpoint_path="/tmp")
        examples = runner._load_jsonl(instruction_data_file)
        assert len(examples) == 4
        assert "messages" in examples[0]
        assert "input" in examples[2]
        assert "prompt" in examples[3]

    def test_load_jsonl_max_samples(self, instruction_data_file):
        """Test max_samples limit."""
        runner = EvalRunner(checkpoint_path="/tmp")
        examples = runner._load_jsonl(instruction_data_file, max_samples=2)
        assert len(examples) == 2

    def test_load_jsonl_empty_file(self, tmp_path):
        """Test loading an empty file."""
        path = tmp_path / "empty.jsonl"
        path.write_text("")
        runner = EvalRunner(checkpoint_path="/tmp")
        examples = runner._load_jsonl(str(path))
        assert examples == []

    def test_load_jsonl_invalid_lines(self, tmp_path):
        """Test loading JSONL with some invalid lines."""
        path = tmp_path / "bad.jsonl"
        path.write_text('{"valid": true}\nnot json\n{"also": "valid"}\n')
        runner = EvalRunner(checkpoint_path="/tmp")
        examples = runner._load_jsonl(str(path))
        assert len(examples) == 2

    def test_extract_prompt_expected_messages(self, runner):
        """Test extraction from messages format."""
        ex = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there"},
            ]
        }
        prompt, expected = runner._extract_prompt_expected(ex)
        assert prompt == "Hello"
        assert expected == "Hi there"

    def test_extract_prompt_expected_input_output(self, runner):
        """Test extraction from input/output format."""
        ex = {"input": "What is X?", "output": "X is Y"}
        prompt, expected = runner._extract_prompt_expected(ex)
        assert prompt == "What is X?"
        assert expected == "X is Y"

    def test_extract_prompt_expected_prompt_completion(self, runner):
        """Test extraction from prompt/completion format."""
        ex = {"prompt": "Ask me", "completion": "Response"}
        prompt, expected = runner._extract_prompt_expected(ex)
        assert prompt == "Ask me"
        assert expected == "Response"

    def test_standalone_metrics_returns_valid_structure(self, runner, instruction_data_file):
        """Test that standalone mode returns expected dict structure."""
        results = runner.compute_loss_perplexity(instruction_data_file)
        assert "loss" in results
        assert "perplexity" in results
        assert "total_examples" in results
        assert results["total_examples"] == 4
        assert "note" in results  # standalone mode marker

    def test_checkpoint_metadata_loading(self, tmp_path):
        """Test loading checkpoint metadata."""
        ckpt_dir = tmp_path / "checkpoint-100"
        ckpt_dir.mkdir()
        (ckpt_dir / "metadata.json").write_text(
            json.dumps({"step": 100, "metrics": {"loss": 1.5}})
        )
        runner = EvalRunner(checkpoint_path=str(ckpt_dir))
        assert runner.checkpoint_metadata["step"] == 100

    def test_checkpoint_metadata_missing(self, tmp_path):
        """Test missing metadata returns defaults."""
        ckpt_dir = tmp_path / "checkpoint-0"
        ckpt_dir.mkdir()
        runner = EvalRunner(checkpoint_path=str(ckpt_dir))
        assert runner.checkpoint_metadata == {"step": 0, "metrics": {}}

    def test_tokenize_simple(self, runner):
        """Test simple character tokenization."""
        text = "hello world"
        tokens = runner._tokenize_simple(text)
        assert len(tokens) == len(text)
        assert all(isinstance(t, int) for t in tokens)

    def test_create_batches(self, runner):
        """Test batch creation."""
        examples = [{"i": i} for i in range(10)]
        batches = runner._create_batches(examples, batch_size=3)
        assert len(batches) == 4
        assert len(batches[0]) == 3
        assert len(batches[-1]) == 1

    def test_run_eval_standalone(self, instruction_data_file):
        """Test full eval pipeline in standalone mode."""
        ckpt_dir = Path(instruction_data_file).parent / "ckpt"
        ckpt_dir.mkdir(exist_ok=True)
        (ckpt_dir / "metadata.json").write_text(json.dumps({"step": 50}))

        runner = EvalRunner(checkpoint_path=str(ckpt_dir))
        results = runner.run_eval(instruction_data_file, max_samples=2)

        assert "loss" in results
        assert "perplexity" in results
        assert "samples" in results
        assert "checkpoint_step" in results
        assert results["checkpoint_step"] == 50


# ─── Test: BenchmarkSuite Scoring ────────────────────────────────────

class TestBenchmarkScoring:
    def test_token_f1_perfect_match(self, suite):
        """Token F1 should be 1.0 for identical texts."""
        text = "the quick brown fox jumps over the lazy dog"
        gen = suite._tokenize_for_scoring(text)
        ref = suite._tokenize_for_scoring(text)
        f1 = suite._compute_token_f1(gen, ref)
        assert f1 == pytest.approx(1.0, abs=1e-6)

    def test_token_f1_no_overlap(self, suite):
        """Token F1 should be 0.0 for completely different texts."""
        gen = suite._tokenize_for_scoring("hello world foo")
        ref = suite._tokenize_for_scoring("goodbye planet bar")
        f1 = suite._compute_token_f1(gen, ref)
        assert f1 == 0.0

    def test_token_f1_partial_overlap(self, suite):
        """Token F1 should be between 0 and 1 for partial overlap."""
        gen = suite._tokenize_for_scoring("the cat sat on the mat")
        ref = suite._tokenize_for_scoring("the cat sat on the floor")
        f1 = suite._compute_token_f1(gen, ref)
        assert 0.0 < f1 < 1.0

    def test_rouge1_perfect(self, suite):
        """ROUGE-1 should be 1.0 for identical texts."""
        text = "hello world this is a test"
        tokens = suite._tokenize_for_scoring(text)
        score = suite._compute_rouge_n(tokens, tokens, n=1)
        assert score == pytest.approx(1.0, abs=1e-6)

    def test_rouge2_no_overlap(self, suite):
        """ROUGE-2 should be 0.0 for completely different texts."""
        gen = suite._tokenize_for_scoring("hello world foo bar")
        ref = suite._tokenize_for_scoring("goodbye planet baz qux")
        score = suite._compute_rouge_n(gen, ref, n=2)
        assert score == 0.0

    def test_rouge1_partial(self, suite):
        """ROUGE-1 should be > 0 for partial overlap."""
        gen = suite._tokenize_for_scoring("the cat sat on the mat")
        ref = suite._tokenize_for_scoring("the cat sat on the floor")
        score = suite._compute_rouge_n(gen, ref, n=1)
        assert score > 0.0

    def test_bleu_perfect(self, suite):
        """BLEU should be 1.0 for identical texts."""
        text = "hello world this is a test"
        tokens = suite._tokenize_for_scoring(text)
        score = suite._compute_bleu(tokens, tokens)
        assert score == pytest.approx(1.0, abs=1e-6)

    def test_bleu_no_overlap(self, suite):
        """BLEU should be ~0.0 for completely different texts."""
        gen = suite._tokenize_for_scoring("hello world")
        ref = suite._tokenize_for_scoring("goodbye planet")
        score = suite._compute_bleu(gen, ref)
        assert score < 1e-6  # near-zero (smoothing prevents exact 0)

    def test_bleu_brevity_penalty(self, suite):
        """BLEU should penalize very short generations."""
        gen = suite._tokenize_for_scoring("hello")
        ref = suite._tokenize_for_scoring("hello world this is a very long sentence")
        score = suite._compute_bleu(gen, ref)
        assert score < 0.5  # brevity penalty should bring it down

    def test_score_generation_empty(self, suite):
        """Score generation with empty strings returns zeros."""
        result = suite._score_generation("", "hello world")
        assert result["token_f1"] == 0.0
        assert result["rouge1_f1"] == 0.0
        assert result["rouge2_f1"] == 0.0
        assert result["bleu"] == 0.0

    def test_score_generation_identical(self, suite):
        """Score generation with identical texts returns perfect scores."""
        text = "The quick brown fox jumps over the lazy dog"
        result = suite._score_generation(text, text)
        assert result["token_f1"] == pytest.approx(1.0, abs=1e-6)
        assert result["rouge1_f1"] == pytest.approx(1.0, abs=1e-6)
        assert result["bleu"] == pytest.approx(1.0, abs=1e-6)

    def test_tokenize_for_scoring_lowercase(self, suite):
        """Tokenization should lowercase text."""
        tokens = suite._tokenize_for_scoring("Hello WORLD")
        assert "hello" in tokens
        assert "world" in tokens

    def test_tokenize_for_scoring_no_punctuation(self, suite):
        """Tokenization should strip punctuation."""
        tokens = suite._tokenize_for_scoring("hello, world!")
        assert "hello" in tokens
        assert "world" in tokens
        # Punctuation should not be tokens
        assert all(t.isalnum() for t in tokens)


# ─── Test: Multiple Choice Benchmark ─────────────────────────────────

class TestMultipleChoiceBenchmark:
    def test_standalone_mode_returns_valid_structure(self, suite, mc_data_file):
        """Test standalone MC benchmark returns valid structure."""
        results = suite.run_multiple_choice(mc_data_file)
        assert "accuracy" in results
        assert "total" in results
        assert "correct" in results
        assert results["total"] == 3
        assert results["benchmark_type"] == "multiple_choice"

    def test_standalone_mode_has_per_category(self, suite, mc_data_file):
        """Test standalone MC has per-category breakdown."""
        results = suite.run_multiple_choice(mc_data_file)
        assert "per_category" in results
        assert "math" in results["per_category"]
        assert "science" in results["per_category"]
        assert "geography" in results["per_category"]

    def test_standalone_mode_has_confidence_stats(self, suite, mc_data_file):
        """Test standalone MC has confidence statistics."""
        results = suite.run_multiple_choice(mc_data_file)
        assert "confidence_mean" in results
        assert "confidence_std" in results
        assert "confidence_median" in results

    def test_empty_data_file(self, suite, tmp_path):
        """Test MC benchmark with empty file."""
        path = tmp_path / "empty.jsonl"
        path.write_text("")
        results = suite.run_multiple_choice(str(path))
        assert "error" in results

    def test_nonexistent_file(self, suite):
        """Test MC benchmark with non-existent file."""
        results = suite.run_multiple_choice("/nonexistent/path.jsonl")
        assert "error" in results or results.get("total", 0) == 0


# ─── Test: Instruction Tuning Benchmark ──────────────────────────────

class TestInstructionTuningBenchmark:
    def test_standalone_mode_returns_valid_structure(self, suite, instruction_data_file):
        """Test standalone IT benchmark returns valid structure."""
        results = suite.run_instruction_tuning(instruction_data_file, max_samples=2)
        assert "exact_match_rate" in results
        assert "avg_token_f1" in results
        assert "avg_rouge1_f1" in results
        assert "avg_rouge2_f1" in results
        assert "avg_bleu" in results
        assert results["benchmark_type"] == "instruction_tuning"

    def test_standalone_mode_returns_zero_metrics(self, suite, instruction_data_file):
        """Test standalone IT benchmark returns zero metrics (no model)."""
        results = suite.run_instruction_tuning(instruction_data_file, max_samples=2)
        # Without a model, generation returns "[MODEL NOT LOADED]"
        # So metrics should be low (not perfect)
        assert results["avg_token_f1"] < 0.5
        assert results["avg_bleu"] < 0.5

    def test_per_sample_details(self, suite, instruction_data_file):
        """Test IT benchmark includes per-sample details."""
        results = suite.run_instruction_tuning(instruction_data_file, max_samples=2)
        assert "per_sample" in results
        assert len(results["per_sample"]) <= 2
        for sample in results["per_sample"]:
            assert "exact_match" in sample
            assert "metrics" in sample
            assert "prompt_preview" in sample


# ─── Test: ComparisonReport ──────────────────────────────────────────

class TestComparisonReport:
    def test_missing_inputs_returns_error(self):
        """Test report generation without both inputs."""
        report = ComparisonReport()
        result = report.generate()
        assert "error" in result

    def test_baseline_only_returns_error(self):
        """Test report with only baseline."""
        report = ComparisonReport()
        report.add_baseline({"loss": 2.5, "perplexity": 12.0})
        result = report.generate()
        assert "error" in result

    def test_valid_comparison(self):
        """Test full comparison report generation."""
        report = ComparisonReport()
        report.add_baseline(
            {
                "loss": 2.5,
                "perplexity": 12.18,
                "token_accuracy": 0.65,
                "total_examples": 100,
            },
            label="baseline",
        )
        report.add_finetuned(
            {
                "loss": 1.8,
                "perplexity": 6.05,
                "token_accuracy": 0.78,
                "total_examples": 100,
            },
            label="fine-tuned",
        )

        result = report.generate()
        assert "summary" in result
        assert "loss" in result["summary"]
        assert result["summary"]["loss"]["improved"] is True
        assert result["summary"]["loss"]["delta"] < 0

    def test_loss_improvement_detected(self):
        """Test that lower loss is correctly marked as improved."""
        report = ComparisonReport()
        report.add_baseline({"loss": 3.0}, label="baseline")
        report.add_finetuned({"loss": 2.0}, label="fine-tuned")
        result = report.generate()

        assert result["summary"]["loss"]["baseline"] == 3.0
        assert result["summary"]["loss"]["finetuned"] == 2.0
        assert result["summary"]["loss"]["improved"] is True

    def test_loss_regression_detected(self):
        """Test that higher loss is correctly marked as not improved."""
        report = ComparisonReport()
        report.add_baseline({"loss": 2.0}, label="baseline")
        report.add_finetuned({"loss": 3.0}, label="fine-tuned")
        result = report.generate()

        assert result["summary"]["loss"]["improved"] is False

    def test_perplexity_improvement(self):
        """Test perplexity comparison."""
        report = ComparisonReport()
        report.add_baseline({"perplexity": 15.0}, label="baseline")
        report.add_finetuned({"perplexity": 10.0}, label="fine-tuned")
        result = report.generate()

        assert result["summary"]["perplexity"]["improved"] is True

    def test_token_accuracy_improvement(self):
        """Test token accuracy comparison."""
        report = ComparisonReport()
        report.add_baseline({"token_accuracy": 0.60}, label="baseline")
        report.add_finetuned({"token_accuracy": 0.75}, label="fine-tuned")
        result = report.generate()

        assert result["summary"]["token_accuracy"]["improved"] is True

    def test_multiple_choice_comparison(self):
        """Test multiple choice accuracy comparison."""
        report = ComparisonReport()
        report.add_baseline(
            {"multiple_choice": {"accuracy": 0.45}}, label="baseline"
        )
        report.add_finetuned(
            {"multiple_choice": {"accuracy": 0.65}}, label="fine-tuned"
        )
        result = report.generate()

        assert "multiple_choice_accuracy" in result["summary"]
        assert result["summary"]["multiple_choice_accuracy"]["improved"] is True

    def test_instruction_tuning_comparison(self):
        """Test instruction tuning metrics comparison."""
        report = ComparisonReport()
        report.add_baseline(
            {
                "instruction_tuning": {
                    "exact_match_rate": 0.10,
                    "avg_token_f1": 0.40,
                    "avg_rouge1_f1": 0.35,
                    "avg_rouge2_f1": 0.20,
                    "avg_bleu": 0.15,
                }
            },
            label="baseline",
        )
        report.add_finetuned(
            {
                "instruction_tuning": {
                    "exact_match_rate": 0.25,
                    "avg_token_f1": 0.60,
                    "avg_rouge1_f1": 0.55,
                    "avg_rouge2_f1": 0.35,
                    "avg_bleu": 0.30,
                }
            },
            label="fine-tuned",
        )
        result = report.generate()

        assert "instruction_tuning_exact_match_rate" in result["summary"]
        assert result["summary"]["instruction_tuning_exact_match_rate"]["improved"]

    def test_verdict_pass(self):
        """Test verdict is PASS when fine-tuned is better."""
        report = ComparisonReport()
        report.add_baseline({"loss": 3.0, "perplexity": 20.0, "token_accuracy": 0.5}, label="baseline")
        report.add_finetuned({"loss": 2.0, "perplexity": 7.0, "token_accuracy": 0.7}, label="fine-tuned")
        result = report.generate()

        assert result["verdict"]["verdict"] == "PASS"

    def test_verdict_fail(self):
        """Test verdict is FAIL when fine-tuned is worse."""
        report = ComparisonReport()
        report.add_baseline({"loss": 2.0, "perplexity": 7.0, "token_accuracy": 0.7}, label="baseline")
        report.add_finetuned({"loss": 3.0, "perplexity": 20.0, "token_accuracy": 0.5}, label="fine-tuned")
        result = report.generate()

        assert result["verdict"]["verdict"] == "FAIL"

    def test_atomic_write(self, tmp_path):
        """Test report is written atomically."""
        report = ComparisonReport()
        report.add_baseline({"loss": 2.0}, label="baseline")
        report.add_finetuned({"loss": 1.5}, label="fine-tuned")

        output_path = tmp_path / "report.json"
        report.generate(output_path=str(output_path))

        assert output_path.exists()
        with open(output_path) as f:
            data = json.load(f)
        assert "summary" in data
        assert "verdict" in data

    def test_atomic_write_no_partial_on_failure(self, tmp_path):
        """Test atomic write doesn't leave partial files on failure."""
        report = ComparisonReport()
        report.add_baseline({"loss": 2.0}, label="baseline")
        report.add_finetuned({"loss": 1.5}, label="fine-tuned")

        output_path = tmp_path / "report.json"
        report.generate(output_path=str(output_path))

        # No .tmp files should remain
        tmp_files = list(tmp_path.glob(".report.json.*.tmp"))
        assert len(tmp_files) == 0

    def test_markdown_output(self):
        """Test markdown report generation."""
        report = ComparisonReport()
        report.add_baseline({"loss": 3.0, "perplexity": 20.0}, label="baseline")
        report.add_finetuned({"loss": 2.0, "perplexity": 7.0}, label="fine-tuned")
        full_report = report.generate()

        md = report.to_markdown(full_report)
        assert "# Model Comparison Report" in md
        assert "## Verdict" in md
        assert "## Key Metrics" in md
        assert "PASS" in md or "FAIL" in md or "INCONCLUSIVE" in md

    def test_metadata_inclusion(self):
        """Test metadata is included in report."""
        report = ComparisonReport()
        report.add_baseline({"loss": 2.0}, label="baseline")
        report.add_finetuned({"loss": 1.5}, label="fine-tuned")
        report.set_metadata(model="gemma-4-26b", steps=5000)

        result = report.generate()
        assert result["metadata"]["model"] == "gemma-4-26b"
        assert result["metadata"]["steps"] == 5000

    def test_per_task_comparison(self):
        """Test per-task comparison with per_dataset results."""
        report = ComparisonReport()
        report.add_baseline(
            {
                "per_dataset": {
                    "/data/test.jsonl": {"loss": 2.5, "perplexity": 12.0},
                    "/data/eval.jsonl": {"loss": 3.0, "perplexity": 20.0},
                }
            },
            label="baseline",
        )
        report.add_finetuned(
            {
                "per_dataset": {
                    "/data/test.jsonl": {"loss": 1.8, "perplexity": 6.0},
                    "/data/eval.jsonl": {"loss": 2.2, "perplexity": 9.0},
                }
            },
            label="fine-tuned",
        )

        result = report.generate(include_per_task=True)
        assert "per_task_comparison" in result
        assert "test.jsonl" in result["per_task_comparison"]
        assert "eval.jsonl" in result["per_task_comparison"]

    def test_delta_analysis_improvements(self):
        """Test delta analysis detects improvements."""
        report = ComparisonReport()
        report.add_baseline({"loss": 3.0, "perplexity": 20.0}, label="baseline")
        report.add_finetuned({"loss": 1.5, "perplexity": 4.5}, label="fine-tuned")
        result = report.generate()

        analysis = result["delta_analysis"]
        assert len(analysis["key_improvements"]) > 0
        assert len(analysis["recommendations"]) > 0

    def test_delta_analysis_regression(self):
        """Test delta analysis detects regressions."""
        report = ComparisonReport()
        report.add_baseline({"loss": 1.5, "perplexity": 4.5}, label="baseline")
        report.add_finetuned({"loss": 3.0, "perplexity": 20.0}, label="fine-tuned")
        result = report.generate()

        analysis = result["delta_analysis"]
        assert len(analysis["regressions"]) > 0


# ─── Test: Integration ───────────────────────────────────────────────

class TestIntegration:
    def test_full_pipeline_standalone(self, instruction_data_file, mc_data_file, tmp_path):
        """Test full eval pipeline in standalone mode (no model)."""
        # Create checkpoint
        ckpt_dir = tmp_path / "checkpoint-100"
        ckpt_dir.mkdir()
        (ckpt_dir / "metadata.json").write_text(json.dumps({"step": 100}))

        # Eval runner
        runner = EvalRunner(checkpoint_path=str(ckpt_dir))
        eval_results = runner.run_eval(instruction_data_file, max_samples=4)

        assert eval_results["loss"] is not None
        assert eval_results["perplexity"] is not None
        assert eval_results["checkpoint_step"] == 100

        # Benchmark suite
        suite = BenchmarkSuite()
        mc_results = suite.run_multiple_choice(mc_data_file)
        assert mc_results["total"] == 3

        it_results = suite.run_instruction_tuning(
            instruction_data_file, max_samples=2
        )
        assert it_results["total"] <= 2

        # Comparison report
        report = ComparisonReport()
        report.add_baseline(
            {"loss": 2.5, "perplexity": 12.0, **eval_results}, label="baseline"
        )
        report.add_finetuned(
            {"loss": 1.8, "perplexity": 6.0, **eval_results}, label="fine-tuned"
        )
        result = report.generate()

        assert "summary" in result
        assert "verdict" in result
        assert "delta_analysis" in result


# ─── Test: Quality Gates ─────────────────────────────────────────────

class TestQualityGates:
    """Test that hard quality thresholds enforce binary PASS/FAIL gates."""

    def test_ppl_regression_over_5pct_fails(self):
        """Perplexity regression >5% must FAIL immediately."""
        report = ComparisonReport()
        report.add_baseline({"loss": 1.5, "perplexity": 4.5}, label="baseline")
        report.add_finetuned({"loss": 1.6, "perplexity": 4.8}, label="fine-tuned")
        result = report.generate()

        verdict = result["verdict"]
        assert verdict["verdict"] == "FAIL"
        assert "gate_violations" in verdict
        assert "PERPLEXITY REGRESSION" in verdict["gate_violations"][0]

    def test_ppl_under_5pct_passes_gate(self):
        """Perplexity regression <5% passes the hard gate."""
        report = ComparisonReport()
        report.add_baseline({"loss": 1.5, "perplexity": 4.5}, label="baseline")
        report.add_finetuned({"loss": 1.52, "perplexity": 4.65}, label="fine-tuned")
        result = report.generate()

        verdict = result["verdict"]
        # Under 5% — passes the gate, scoring verdict applies
        assert "PERPLEXITY" not in str(verdict.get("gate_violations", []))

    def test_token_accuracy_drop_over_2pp_fails(self):
        """Token accuracy drop >2 percentage points must FAIL."""
        report = ComparisonReport()
        report.add_baseline(
            {"loss": 1.5, "perplexity": 4.5, "token_accuracy": 0.85},
            label="baseline",
        )
        report.add_finetuned(
            {"loss": 1.5, "perplexity": 4.5, "token_accuracy": 0.82},
            label="fine-tuned",
        )
        result = report.generate()

        verdict = result["verdict"]
        assert verdict["verdict"] == "FAIL"
        assert "TOKEN ACCURACY DROP" in verdict["gate_violations"][0]

    def test_aux_loss_spike_over_3x_fails(self):
        """Router aux_loss spike >3x baseline must FAIL (routing collapse)."""
        report = ComparisonReport()
        baseline = {
            "loss": 1.5,
            "perplexity": 4.5,
            "per_dataset": {
                "test.jsonl": {
                    "moe_metrics": {
                        "avg_router_aux_loss": 0.001,
                        "avg_router_z_loss": 0.0005,
                    }
                }
            },
        }
        finetuned = {
            "loss": 1.5,
            "perplexity": 4.5,
            "per_dataset": {
                "test.jsonl": {
                    "moe_metrics": {
                        "avg_router_aux_loss": 0.005,  # 5x spike
                        "avg_router_z_loss": 0.0006,
                    }
                }
            },
        }
        report.add_baseline(baseline, label="baseline")
        report.add_finetuned(finetuned, label="fine-tuned")
        result = report.generate()

        verdict = result["verdict"]
        assert verdict["verdict"] == "FAIL"
        assert "AUX_LOSS SPIKE" in verdict["gate_violations"][0]

    def test_loss_regression_over_10pct_fails(self):
        """Loss regression >10% must FAIL."""
        report = ComparisonReport()
        report.add_baseline({"loss": 1.5, "perplexity": 4.5}, label="baseline")
        report.add_finetuned({"loss": 1.7, "perplexity": 4.6}, label="fine-tuned")
        result = report.generate()

        verdict = result["verdict"]
        assert verdict["verdict"] == "FAIL"
        # Loss: 1.5 → 1.7 = 13.3% regression (>10%) — triggers loss gate
        # PPL: 4.5 → 4.6 = 2.2% (under 5%) — passes PPL gate
        assert "LOSS REGRESSION" in verdict["gate_violations"][0]

    def test_all_gates_pass_clean(self):
        """When all metrics improve, verdict is PASS with no violations."""
        report = ComparisonReport()
        report.add_baseline(
            {"loss": 2.0, "perplexity": 7.4, "token_accuracy": 0.80},
            label="baseline",
        )
        report.add_finetuned(
            {"loss": 1.5, "perplexity": 4.5, "token_accuracy": 0.85},
            label="fine-tuned",
        )
        result = report.generate()

        verdict = result["verdict"]
        assert verdict["verdict"] == "PASS"
        assert "gate_violations" not in verdict or len(verdict.get("gate_violations", [])) == 0

    def test_quality_thresholds_exported(self):
        """QUALITY_THRESHOLDS must be importable from the package."""
        from gpu_finetune_campaign.eval_harness import QUALITY_THRESHOLDS

        assert "max_perplexity_regression_pct" in QUALITY_THRESHOLDS
        assert QUALITY_THRESHOLDS["max_perplexity_regression_pct"] == 5.0
        assert QUALITY_THRESHOLDS["max_token_accuracy_drop_pp"] == 2.0
        assert QUALITY_THRESHOLDS["max_aux_loss_spike_factor"] == 3.0
