"""Benchmark suite — MMLU-style multiple choice + custom instruction-tuning evals.

Two eval types:
1. MULTIPLE_CHOICE: MMLU-style questions with A/B/C/D options.
   Scoring: accuracy, per-category breakdown, confidence distribution.
2. INSTRUCTION_TUNING: Our instruction-tuning format evaluation.
   Scoring: exact match, token F1, ROUGE-style n-gram overlap.

Both produce structured JSON output compatible with the ComparisonReport.

Usage:
  suite = BenchmarkSuite(model, tokenizer, device)
  mc_results = suite.run_multiple_choice("data/mmlu_test.jsonl")
  it_results = suite.run_instruction_tuning("data/eval.jsonl")
"""

import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class BenchmarkSuite:
    """Runs benchmark evals against a loaded model."""

    # MMLU-style option tokens
    OPTION_TOKENS = ["A", "B", "C", "D", "a", "b", "c", "d"]
    OPTION_CHOICES = ["A", "B", "C", "D"]

    def __init__(
        self,
        model: Optional[object] = None,
        tokenizer: Optional[object] = None,
        device: Optional[torch.device] = None,
        moe_config: Optional[Dict] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.moe_config = moe_config or {}

    # ─── MMLU-Style Multiple Choice ─────────────────────────────────

    def run_multiple_choice(
        self,
        data_path: str,
        max_samples: Optional[int] = None,
        batch_size: int = 16,
    ) -> Dict[str, Any]:
        """Run MMLU-style multiple choice evaluation.

        Input JSONL format per line:
        {
            "question": "What is the capital of France?",
            "choices": {"A": "London", "B": "Paris", "C": "Berlin", "D": "Madrid"},
            "answer": "B",
            "category": "geography"  # optional
        }

        Scoring: For each question, compute log-prob of each option letter
        appearing as the first generated token. Pick highest prob.

        Returns:
            Dict with accuracy, per-category breakdown, confusion, confidence
        """
        examples = self._load_jsonl(data_path, max_samples)
        if not examples:
            return {"error": "No examples", "data_path": data_path}

        start_time = time.time()
        correct = 0
        total = 0
        per_category = {}  # category -> {correct, total}
        confusion = {}  # (predicted, actual) -> count
        confidences = []  # list of confidence scores
        errors = []

        for i, ex in enumerate(examples):
            try:
                result = self._score_multiple_choice(ex)
                is_correct = result["predicted"] == result["answer"]

                if is_correct:
                    correct += 1
                total += 1

                # Per-category
                cat = ex.get("category", "uncategorized")
                if cat not in per_category:
                    per_category[cat] = {"correct": 0, "total": 0}
                per_category[cat]["total"] += 1
                if is_correct:
                    per_category[cat]["correct"] += 1

                # Confusion matrix
                key = (result["predicted"], result["answer"])
                confusion[key] = confusion.get(key, 0) + 1

                # Confidence
                confidences.append(result["confidence"])

            except Exception as e:
                errors.append({"index": i, "error": str(e)})

        elapsed = time.time() - start_time
        accuracy = correct / max(total, 1)

        # Confidence stats
        conf_array = np.array(confidences) if confidences else np.array([0])

        return {
            "benchmark_type": "multiple_choice",
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
            "per_category": {
                cat: {
                    "accuracy": v["correct"] / max(v["total"], 1),
                    "correct": v["correct"],
                    "total": v["total"],
                }
                for cat, v in per_category.items()
            },
            "confidence_mean": float(np.mean(conf_array)),
            "confidence_std": float(np.std(conf_array)),
            "confidence_median": float(np.median(conf_array)),
            "confusion": {
                f"{k[0]}_predicted_{k[1]}_actual": v for k, v in confusion.items()
            },
            "eval_time_seconds": elapsed,
            "samples_per_second": total / max(elapsed, 0.001),
            "errors": errors[:10],  # cap at 10
            "data_path": data_path,
        }

    def _score_multiple_choice(self, example: Dict) -> Dict[str, Any]:
        """Score a single multiple choice question.

        Strategy: Tokenize question + choices, get log-probs for each
        option letter token at the position right after the prompt.
        """
        question = example["question"]
        choices = example["choices"]
        answer = example["answer"].strip().upper()

        if self.model is not None and self.tokenizer is not None:
            return self._score_with_model(question, choices, answer)
        else:
            return self._score_without_model(question, choices, answer)

    def _score_with_model(
        self, question: str, choices: Dict[str, str], answer: str
    ) -> Dict[str, Any]:
        """Score using actual model log-probabilities."""
        # Build prompt: "Question: ...\n\nA) ...\nB) ...\nC) ...\nD) ...\n\nAnswer:"
        prompt = self._format_multiple_choice_prompt(question, choices)

        # Tokenize prompt
        prompt_tokens = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=True
        ).to(self.device)

        # Get model logits for the next token
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(
                input_ids=prompt_tokens["input_ids"],
                attention_mask=prompt_tokens.get("attention_mask"),
            )

        # Get logits at the last position (next-token prediction)
        last_logits = outputs.logits[0, -1, :]  # [vocab_size]

        # Compute log-prob for each option letter
        option_logprobs = {}
        for opt_letter in self.OPTION_CHOICES:
            if opt_letter in choices:  # Only score letters that exist
                token_id = self.tokenizer.encode(opt_letter, add_special_tokens=False)
                if len(token_id) == 1:
                    log_prob = F.log_softmax(last_logits, dim=0)[token_id[0]].item()
                    option_logprobs[opt_letter] = log_prob

        # Normalize to probabilities
        if option_logprobs:
            max_logprob = max(option_logprobs.values())
            probs = {
                k: math.exp(v - max_logprob) for k, v in option_logprobs.items()
            }
            total_prob = sum(probs.values())
            probs_normalized = {k: v / total_prob for k, v in probs.items()}
        else:
            # Fallback: uniform
            n = len(choices)
            probs_normalized = {k: 1.0 / n for k in choices}

        predicted = max(probs_normalized, key=probs_normalized.get)
        confidence = probs_normalized.get(predicted, 0.0)

        return {
            "predicted": predicted,
            "answer": answer,
            "confidence": confidence,
            "option_probs": probs_normalized,
        }

    def _score_without_model(
        self, question: str, choices: Dict[str, str], answer: str
    ) -> Dict[str, Any]:
        """Standalone scoring without model (heuristic baseline).

        Uses a simple keyword matching heuristic as a floor baseline.
        """
        # This is a fallback — always lower bound of real model performance
        # Return random guess with low confidence
        import random
        options = list(choices.keys())
        predicted = random.choice(options) if options else "A"

        return {
            "predicted": predicted,
            "answer": answer,
            "confidence": 0.25,  # random baseline confidence
            "option_probs": {k: 1.0 / len(options) for k in options},
            "note": "RANDOM BASELINE — no model loaded",
        }

    def _format_multiple_choice_prompt(
        self, question: str, choices: Dict[str, str]
    ) -> str:
        """Format a multiple choice question as a prompt."""
        lines = [f"Question: {question}", ""]
        for letter in self.OPTION_CHOICES:
            if letter in choices:
                lines.append(f"{letter}) {choices[letter]}")
        lines.append("")
        lines.append("Answer:")
        return "\n".join(lines)

    # ─── Instruction-Tuning Evaluation ──────────────────────────────

    def run_instruction_tuning(
        self,
        data_path: str,
        max_samples: Optional[int] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.1,  # Low temp for eval determinism
    ) -> Dict[str, Any]:
        """Run instruction-tuning format evaluation.

        Input JSONL format per line:
        {
            "messages": [
                {"role": "user", "content": "Explain quantum computing"},
                {"role": "assistant", "content": "Quantum computing uses..."}
            ]
        }

        Scoring:
        - Exact Match (EM): Generated text matches reference exactly
        - Token F1: Token-level precision/recall/F1
        - ROUGE-1: Unigram overlap (F1)
        - ROUGE-2: Bigram overlap (F1)
        - BLEU: N-gram precision with brevity penalty

        Returns:
            Dict with per-metric scores and per-sample details
        """
        examples = self._load_jsonl(data_path, max_samples)
        if not examples:
            return {"error": "No examples", "data_path": data_path}

        start_time = time.time()
        results = []
        exact_matches = 0
        total = 0

        for i, ex in enumerate(examples):
            prompt, reference = self._extract_prompt_reference(ex)
            if not reference.strip():
                continue

            generated = self._generate_response(prompt, max_new_tokens, temperature)

            # Compute all metrics
            metrics = self._score_generation(generated, reference)

            is_em = generated.strip() == reference.strip()
            if is_em:
                exact_matches += 1
            total += 1

            results.append({
                "index": i,
                "prompt_preview": prompt[:100],
                "reference_preview": reference[:100],
                "generated_preview": generated[:100],
                "exact_match": is_em,
                "metrics": metrics,
            })

        elapsed = time.time() - start_time

        # Aggregate
        if results:
            avg_token_f1 = np.mean([r["metrics"]["token_f1"] for r in results])
            avg_rouge1 = np.mean([r["metrics"]["rouge1_f1"] for r in results])
            avg_rouge2 = np.mean([r["metrics"]["rouge2_f1"] for r in results])
            avg_bleu = np.mean([r["metrics"]["bleu"] for r in results])
        else:
            avg_token_f1 = avg_rouge1 = avg_rouge2 = avg_bleu = 0.0

        return {
            "benchmark_type": "instruction_tuning",
            "exact_match_rate": exact_matches / max(total, 1),
            "exact_matches": exact_matches,
            "total": total,
            "avg_token_f1": float(avg_token_f1),
            "avg_rouge1_f1": float(avg_rouge1),
            "avg_rouge2_f1": float(avg_rouge2),
            "avg_bleu": float(avg_bleu),
            "eval_time_seconds": elapsed,
            "samples_per_second": total / max(elapsed, 0.001),
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "per_sample": results[:50],  # cap at 50 for report size
            "data_path": data_path,
        }

    def _extract_prompt_reference(self, example: Dict) -> Tuple[str, str]:
        """Extract (prompt, reference) from an instruction-tuning example."""
        if "messages" in example:
            messages = example["messages"]
            prompt_parts = []
            reference = ""
            for msg in messages:
                role = msg.get("role", "")
                content = msg.get("content", "")
                if role == "user":
                    prompt_parts.append(content)
                elif role == "assistant":
                    reference = content
            return "\n".join(prompt_parts), reference
        elif "input" in example and "output" in example:
            return example["input"], example["output"]
        elif "prompt" in example and "completion" in example:
            return example["prompt"], example["completion"]
        return "", ""

    def _generate_response(
        self, prompt: str, max_new_tokens: int, temperature: float
    ) -> str:
        """Generate a response to the prompt."""
        if self.model is None or self.tokenizer is None:
            return "[MODEL NOT LOADED]"

        self.model.eval()

        # Format as chat template if available
        if hasattr(self.tokenizer, "apply_chat_template"):
            messages = [{"role": "user", "content": prompt}]
            formatted = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            formatted = f"<user>{prompt}</user><assistant>"

        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.device)
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0.0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated_tokens = outputs[0][input_len:]
        return self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    def _score_generation(
        self, generated: str, reference: str
    ) -> Dict[str, float]:
        """Score a generated response against a reference.

        Returns dict with: token_f1, rouge1_f1, rouge2_f1, bleu
        """
        gen_tokens = self._tokenize_for_scoring(generated)
        ref_tokens = self._tokenize_for_scoring(reference)

        if not ref_tokens:
            return {"token_f1": 0.0, "rouge1_f1": 0.0, "rouge2_f1": 0.0, "bleu": 0.0}
        if not gen_tokens:
            return {"token_f1": 0.0, "rouge1_f1": 0.0, "rouge2_f1": 0.0, "bleu": 0.0}

        return {
            "token_f1": self._compute_token_f1(gen_tokens, ref_tokens),
            "rouge1_f1": self._compute_rouge_n(gen_tokens, ref_tokens, n=1),
            "rouge2_f1": self._compute_rouge_n(gen_tokens, ref_tokens, n=2),
            "bleu": self._compute_bleu(gen_tokens, ref_tokens),
        }

    # ─── Scoring Functions ──────────────────────────────────────────

    def _tokenize_for_scoring(self, text: str) -> List[str]:
        """Simple tokenization for scoring (word-level, lowercase)."""
        text = text.lower().strip()
        # Remove punctuation, split on whitespace
        tokens = re.findall(r"\b\w+\b", text)
        return tokens

    def _compute_token_f1(
        self, gen_tokens: List[str], ref_tokens: List[str]
    ) -> float:
        """Token-level F1 score."""
        gen_counts = Counter(gen_tokens)
        ref_counts = Counter(ref_tokens)

        # Intersection
        overlap = sum((gen_counts & ref_counts).values())

        if overlap == 0:
            return 0.0

        precision = overlap / len(gen_tokens)
        recall = overlap / len(ref_tokens)
        return 2 * precision * recall / (precision + recall)

    def _compute_rouge_n(
        self, gen_tokens: List[str], ref_tokens: List[str], n: int = 1
    ) -> float:
        """ROUGE-N: n-gram overlap F1 (simplified)."""
        def get_ngrams(tokens, n):
            return [
                tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)
            ]

        gen_ngrams = get_ngrams(gen_tokens, n)
        ref_ngrams = get_ngrams(ref_tokens, n)

        if not ref_ngrams:
            return 0.0

        gen_counts = Counter(gen_ngrams)
        ref_counts = Counter(ref_ngrams)

        overlap = sum((gen_counts & ref_counts).values())
        if overlap == 0:
            return 0.0

        precision = overlap / len(gen_ngrams)
        recall = overlap / len(ref_ngrams)
        return 2 * precision * recall / (precision + recall)

    def _compute_bleu(
        self, gen_tokens: List[str], ref_tokens: List[str]
    ) -> float:
        """Simplified BLEU score (1-4 gram with brevity penalty).

        Pure Python implementation — no external dependencies.
        """
        if not gen_tokens or not ref_tokens:
            return 0.0

        # Brevity penalty
        bp = min(1.0, len(gen_tokens) / max(len(ref_tokens), 1))
        brevity_penalty = math.exp(1 - 1.0 / bp) if bp > 0 else 0.0

        # N-gram precisions (1-4)
        precisions = []
        for n in range(1, 5):
            gen_ngrams = [
                tuple(gen_tokens[i : i + n]) for i in range(len(gen_tokens) - n + 1)
            ]
            ref_ngrams = [
                tuple(ref_tokens[i : i + n]) for i in range(len(ref_tokens) - n + 1)
            ]

            if not gen_ngrams or not ref_ngrams:
                precisions.append(0.0)
                continue

            gen_counts = Counter(gen_ngrams)
            ref_counts = Counter(ref_ngrams)
            overlap = sum((gen_counts & ref_counts).values())

            precisions.append(overlap / len(gen_ngrams))

        # Geometric mean with smoothing
        log_sum = sum(math.log(max(p, 1e-10)) for p in precisions)
        geo_mean = math.exp(log_sum / len(precisions))

        return brevity_penalty * geo_mean

    # ─── Utility ────────────────────────────────────────────────────

    def _load_jsonl(
        self, path: str, max_samples: Optional[int] = None
    ) -> List[Dict]:
        """Load JSONL data."""
        examples = []
        path = Path(path)
        if not path.exists():
            return examples
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        examples.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
                if max_samples and len(examples) >= max_samples:
                    break
        return examples

    def run_all_benchmarks(
        self,
        mc_data: Optional[str] = None,
        it_data: Optional[str] = None,
        max_samples: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run all available benchmarks.

        Args:
            mc_data: Path to multiple choice JSONL (MMLU-style)
            it_data: Path to instruction-tuning JSONL
            max_samples: Limit samples per benchmark

        Returns:
            Dict with all benchmark results
        """
        results = {}

        if mc_data and Path(mc_data).exists():
            results["multiple_choice"] = self.run_multiple_choice(
                mc_data, max_samples=max_samples
            )

        if it_data and Path(it_data).exists():
            results["instruction_tuning"] = self.run_instruction_tuning(
                it_data, max_samples=max_samples
            )

        return results
