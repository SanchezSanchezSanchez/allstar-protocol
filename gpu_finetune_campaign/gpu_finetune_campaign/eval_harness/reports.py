"""ComparisonReport — baseline vs fine-tuned model comparison.

Generates structured JSON reports comparing:
  - Baseline model (pre-training checkpoint)
  - Fine-tuned model (post-training checkpoint)

Per-task metrics:
  - Loss / Perplexity deltas
  - Token accuracy changes
  - Multiple choice accuracy
  - Instruction-tuning scores (EM, token F1, ROUGE, BLEU)
  - MoE health metrics

Output: Clean JSON summary suitable for dashboards, CI gates, and human review.

Usage:
  report = ComparisonReport()
  report.add_baseline(baseline_results)
  report.add_finetuned(finetuned_results)
  summary = report.generate(output_path="reports/comparison.json")
"""

import json
import math
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# ─── Quality Gates (hard thresholds — no checkpoint ships past these) ──
# These are enforced BEFORE the scoring verdict. Any gate violation = FAIL.
QUALITY_THRESHOLDS = {
    # Perplexity: fine-tuned cannot be >5% worse than baseline
    "max_perplexity_regression_pct": 5.0,
    # Token accuracy: fine-tuned cannot drop >2pp from baseline
    "max_token_accuracy_drop_pp": 2.0,
    # Router aux_loss: fine-tuned cannot exceed 3x baseline (routing collapse)
    "max_aux_loss_spike_factor": 3.0,
    # Router z_loss: fine-tuned cannot exceed 5x baseline (unstable routing)
    "max_z_loss_spike_factor": 5.0,
    # Loss: fine-tuned cannot be >10% worse than baseline
    "max_loss_regression_pct": 10.0,
}


class ComparisonReport:
    """Generates comparison reports between baseline and fine-tuned models."""

    def __init__(self):
        self.baseline = None
        self.finetuned = None
        self.metadata = {}

    def add_baseline(self, results: Dict[str, Any], label: str = "baseline"):
        """Add baseline (pre-training) evaluation results."""
        self.baseline = {
            "label": label,
            "results": results,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def add_finetuned(self, results: Dict[str, Any], label: str = "fine-tuned"):
        """Add fine-tuned (post-training) evaluation results."""
        self.finetuned = {
            "label": label,
            "results": results,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def set_metadata(self, **kwargs):
        """Set report metadata (model name, training config, etc.)."""
        self.metadata.update(kwargs)

    def generate(
        self,
        output_path: Optional[str] = None,
        include_per_task: bool = True,
    ) -> Dict[str, Any]:
        """Generate the comparison report.

        Args:
            output_path: If provided, write JSON to this path (atomic write)
            include_per_task: Whether to include per-sample details

        Returns:
            Full report dict
        """
        if self.baseline is None or self.finetuned is None:
            return {
                "error": "Both baseline and fine-tuned results required",
                "has_baseline": self.baseline is not None,
                "has_finetuned": self.finetuned is not None,
            }

        report = {
            "report_version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "metadata": self.metadata,
            "summary": self._compute_summary(),
            "per_task_comparison": self._per_task_comparison()
            if include_per_task
            else None,
            "delta_analysis": self._delta_analysis(),
            "verdict": self._compute_verdict(),
        }

        # Atomic write if output path specified
        if output_path:
            self._atomic_write(report, output_path)

        return report

    def _compute_summary(self) -> Dict[str, Any]:
        """High-level summary of baseline vs fine-tuned."""
        baseline = self.baseline["results"]
        finetuned = self.finetuned["results"]

        summary = {
            "baseline_label": self.baseline["label"],
            "finetuned_label": self.finetuned["label"],
            "baseline_step": baseline.get("aggregate", {}).get("checkpoint_step"),
            "finetuned_step": finetuned.get("aggregate", {}).get("checkpoint_step"),
        }

        # Loss comparison
        bl_loss = self._get_metric(baseline, "loss")
        ft_loss = self._get_metric(finetuned, "loss")
        if bl_loss is not None and ft_loss is not None:
            delta = ft_loss - bl_loss
            pct_change = (delta / bl_loss * 100) if bl_loss != 0 else 0
            summary["loss"] = {
                "baseline": round(bl_loss, 4),
                "finetuned": round(ft_loss, 4),
                "delta": round(delta, 4),
                "pct_change": round(pct_change, 2),
                "improved": delta < 0,
            }

        # Perplexity comparison
        bl_ppl = self._get_metric(baseline, "perplexity")
        ft_ppl = self._get_metric(finetuned, "perplexity")
        if bl_ppl is not None and ft_ppl is not None:
            delta = ft_ppl - bl_ppl
            pct_change = (delta / bl_ppl * 100) if bl_ppl != 0 else 0
            summary["perplexity"] = {
                "baseline": round(bl_ppl, 2),
                "finetuned": round(ft_ppl, 2),
                "delta": round(delta, 2),
                "pct_change": round(pct_change, 2),
                "improved": delta < 0,
            }

        # Token accuracy comparison
        bl_acc = self._get_metric(baseline, "token_accuracy")
        ft_acc = self._get_metric(finetuned, "token_accuracy")
        if bl_acc is not None and ft_acc is not None:
            delta = ft_acc - bl_acc
            summary["token_accuracy"] = {
                "baseline": round(bl_acc, 4),
                "finetuned": round(ft_acc, 4),
                "delta": round(delta, 4),
                "improved": delta > 0,
            }

        # Multiple choice comparison
        bl_mc = self._get_benchmark(baseline, "multiple_choice")
        ft_mc = self._get_benchmark(finetuned, "multiple_choice")
        if bl_mc and ft_mc:
            bl_mc_acc = bl_mc.get("accuracy")
            ft_mc_acc = ft_mc.get("accuracy")
            if bl_mc_acc is not None and ft_mc_acc is not None:
                delta = ft_mc_acc - bl_mc_acc
                summary["multiple_choice_accuracy"] = {
                    "baseline": round(bl_mc_acc, 4),
                    "finetuned": round(ft_mc_acc, 4),
                    "delta": round(delta, 4),
                    "improved": delta > 0,
                }

        # Instruction tuning comparison
        bl_it = self._get_benchmark(baseline, "instruction_tuning")
        ft_it = self._get_benchmark(finetuned, "instruction_tuning")
        if bl_it and ft_it:
            it_metrics = ["exact_match_rate", "avg_token_f1", "avg_rouge1_f1",
                          "avg_rouge2_f1", "avg_bleu"]
            for metric in it_metrics:
                bl_val = bl_it.get(metric)
                ft_val = ft_it.get(metric)
                if bl_val is not None and ft_val is not None:
                    delta = ft_val - bl_val
                    summary[f"instruction_tuning_{metric}"] = {
                        "baseline": round(bl_val, 4),
                        "finetuned": round(ft_val, 4),
                        "delta": round(delta, 4),
                        "improved": delta > 0,
                    }

        return summary

    def _per_task_comparison(self) -> Dict[str, Any]:
        """Per-task (per-dataset) comparison details."""
        baseline = self.baseline["results"]
        finetuned = self.finetuned["results"]

        # Collect all dataset paths
        all_datasets = set()
        bl_per_ds = baseline.get("per_dataset", {})
        ft_per_ds = finetuned.get("per_dataset", {})
        all_datasets.update(bl_per_ds.keys())
        all_datasets.update(ft_per_ds.keys())

        per_task = {}
        for ds_path in sorted(all_datasets):
            bl_result = bl_per_ds.get(ds_path, {})
            ft_result = ft_per_ds.get(ds_path, {})

            task_compare = {"data_path": ds_path}

            # Compare each available metric
            for metric in ["loss", "perplexity", "token_accuracy"]:
                bl_val = bl_result.get(metric)
                ft_val = ft_result.get(metric)
                if bl_val is not None and ft_val is not None:
                    task_compare[metric] = {
                        "baseline": round(bl_val, 4),
                        "finetuned": round(ft_val, 4),
                        "delta": round(ft_val - bl_val, 4),
                    }

            per_task[Path(ds_path).name] = task_compare

        return per_task

    def _delta_analysis(self) -> Dict[str, Any]:
        """Analyze what changed and why it matters."""
        baseline = self.baseline["results"]
        finetuned = self.finetuned["results"]

        analysis = {
            "key_improvements": [],
            "regressions": [],
            "neutral": [],
            "recommendations": [],
        }

        # Check loss improvement
        bl_loss = self._get_metric(baseline, "loss")
        ft_loss = self._get_metric(finetuned, "loss")
        if bl_loss is not None and ft_loss is not None:
            loss_pct = (ft_loss - bl_loss) / bl_loss * 100 if bl_loss != 0 else 0
            if loss_pct < -5:
                analysis["key_improvements"].append(
                    f"Loss decreased by {abs(loss_pct):.1f}% — significant improvement"
                )
                analysis["recommendations"].append(
                    "Strong loss reduction — model is learning the target distribution"
                )
            elif loss_pct < 0:
                analysis["key_improvements"].append(
                    f"Loss decreased by {abs(loss_pct):.1f}% — modest improvement"
                )
            elif loss_pct > 5:
                analysis["regressions"].append(
                    f"Loss increased by {loss_pct:.1f}% — possible overfitting or training issue"
                )
                analysis["recommendations"].append(
                    "Check for overfitting: compare train vs eval loss gap"
                )
            else:
                analysis["neutral"].append(
                    f"Loss change minimal ({loss_pct:+.1f}%) — within noise"
                )

        # Check perplexity
        bl_ppl = self._get_metric(baseline, "perplexity")
        ft_ppl = self._get_metric(finetuned, "perplexity")
        if bl_ppl is not None and ft_ppl is not None:
            if ft_ppl < bl_ppl * 0.9:
                analysis["key_improvements"].append(
                    f"Perplexity improved: {bl_ppl:.1f} → {ft_ppl:.1f}"
                )
            elif ft_ppl > bl_ppl * 1.1:
                analysis["regressions"].append(
                    f"Perplexity worsened: {bl_ppl:.1f} → {ft_ppl:.1f}"
                )

        # Check MoE health
        bl_moe = baseline.get("aggregate", {}).get("moe_metrics", {})
        ft_moe = finetuned.get("aggregate", {}).get("moe_metrics", {})

        # Only compare if both have MoE metrics from the same eval run
        # MoE metrics come from per-dataset results, not aggregate
        bl_ds_moe = self._get_first_moe_metrics(baseline)
        ft_ds_moe = self._get_first_moe_metrics(finetuned)

        if bl_ds_moe and ft_ds_moe:
            bl_aux = bl_ds_moe.get("avg_router_aux_loss")
            ft_aux = ft_ds_moe.get("avg_router_aux_loss")
            if bl_aux is not None and ft_aux is not None:
                aux_delta = ft_aux - bl_aux
                if aux_delta < -0.1:
                    analysis["key_improvements"].append(
                        f"Router aux_loss improved: {bl_aux:.4f} → {ft_aux:.4f}"
                        " (better expert balancing)"
                    )
                elif aux_delta > 0.1:
                    analysis["regressions"].append(
                        f"Router aux_loss worsened: {bl_aux:.4f} → {ft_aux:.4f}"
                        " (possible expert collapse)"
                    )
                    analysis["recommendations"].append(
                        "Consider increasing router_aux_loss_coef to improve expert balance"
                    )

            bl_z = bl_ds_moe.get("avg_router_z_loss")
            ft_z = ft_ds_moe.get("avg_router_z_loss")
            if bl_z is not None and ft_z is not None:
                z_delta = ft_z - bl_z
                if z_delta > 0.05:
                    analysis["regressions"].append(
                        f"Router z_loss increased: {bl_z:.4f} → {ft_z:.4f}"
                        " (unstable router logits)"
                    )
                    analysis["recommendations"].append(
                        "Router logits becoming unstable — consider reducing learning rate"
                    )

        # Check instruction tuning
        bl_it = self._get_benchmark(baseline, "instruction_tuning")
        ft_it = self._get_benchmark(finetuned, "instruction_tuning")
        if bl_it and ft_it:
            bl_em = bl_it.get("exact_match_rate", 0)
            ft_em = ft_it.get("exact_match_rate", 0)
            if ft_em > bl_em + 0.05:
                analysis["key_improvements"].append(
                    f"Exact match rate improved: {bl_em:.1%} → {ft_em:.1%}"
                )
            elif ft_em < bl_em - 0.05:
                analysis["regressions"].append(
                    f"Exact match rate dropped: {bl_em:.1%} → {ft_em:.1%}"
                )

        # Check for regressions in multiple choice
        bl_mc = self._get_benchmark(baseline, "multiple_choice")
        ft_mc = self._get_benchmark(finetuned, "multiple_choice")
        if bl_mc and ft_mc:
            bl_mc_acc = bl_mc.get("accuracy", 0)
            ft_mc_acc = ft_mc.get("accuracy", 0)
            if ft_mc_acc < bl_mc_acc - 0.05:
                analysis["regressions"].append(
                    f"Multiple choice accuracy dropped: {bl_mc_acc:.1%} → {ft_mc_acc:.1%}"
                )
                analysis["recommendations"].append(
                    "Fine-tuning may be causing capability loss — check for catastrophic forgetting"
                )

        # Default recommendation if everything looks good
        if not analysis["recommendations"] and analysis["key_improvements"]:
            analysis["recommendations"].append(
                "All metrics improved or stable — safe to proceed with next training phase"
            )
        elif not analysis["recommendations"] and not analysis["key_improvements"]:
            analysis["recommendations"].append(
                "Metrics within noise — consider longer training or more data"
            )

        return analysis

    def _compute_verdict(self) -> Dict[str, Any]:
        """Compute overall verdict: does the fine-tune help or hurt?

        Phase 1 — Hard quality gates (any violation = FAIL immediately).
        Phase 2 — Scoring verdict (only if all gates pass).
        """
        summary = self._compute_summary()
        baseline = self.baseline["results"]
        finetuned = self.finetuned["results"]
        thresholds = QUALITY_THRESHOLDS

        # ─── Phase 1: Hard quality gates ─────────────────────────────
        gate_violations = []

        # Gate 1: Perplexity regression > 5%
        if "perplexity" in summary:
            bl_ppl = summary["perplexity"]["baseline"]
            ft_ppl = summary["perplexity"]["finetuned"]
            if bl_ppl > 0:
                ppl_regression_pct = (ft_ppl - bl_ppl) / bl_ppl * 100
                if ppl_regression_pct > thresholds["max_perplexity_regression_pct"]:
                    gate_violations.append(
                        f"PERPLEXITY REGRESSION {ppl_regression_pct:.1f}% "
                        f"(>{thresholds['max_perplexity_regression_pct']}% threshold): "
                        f"{bl_ppl:.1f} → {ft_ppl:.1f}"
                    )

        # Gate 2: Token accuracy drop > 2pp
        if "token_accuracy" in summary:
            bl_acc = summary["token_accuracy"]["baseline"]
            ft_acc = summary["token_accuracy"]["finetuned"]
            acc_drop_pp = (bl_acc - ft_acc) * 100
            if acc_drop_pp > thresholds["max_token_accuracy_drop_pp"]:
                gate_violations.append(
                    f"TOKEN ACCURACY DROP {acc_drop_pp:.1f}pp "
                    f"(>{thresholds['max_token_accuracy_drop_pp']}pp threshold): "
                    f"{bl_acc:.4f} → {ft_acc:.4f}"
                )

        # Gate 3: Aux_loss spike > 3x baseline
        bl_ds_moe = self._get_first_moe_metrics(baseline)
        ft_ds_moe = self._get_first_moe_metrics(finetuned)
        if bl_ds_moe and ft_ds_moe:
            bl_aux = bl_ds_moe.get("avg_router_aux_loss")
            ft_aux = ft_ds_moe.get("avg_router_aux_loss")
            if bl_aux is not None and ft_aux is not None and bl_aux > 0:
                aux_factor = ft_aux / bl_aux
                if aux_factor > thresholds["max_aux_loss_spike_factor"]:
                    gate_violations.append(
                        f"AUX_LOSS SPIKE {aux_factor:.1f}x "
                        f"(>{thresholds['max_aux_loss_spike_factor']}x threshold): "
                        f"{bl_aux:.4f} → {ft_aux:.4f}"
                    )

            # Gate 4: Z_loss spike > 5x baseline
            bl_z = bl_ds_moe.get("avg_router_z_loss")
            ft_z = ft_ds_moe.get("avg_router_z_loss")
            if bl_z is not None and ft_z is not None and bl_z > 0:
                z_factor = ft_z / bl_z
                if z_factor > thresholds["max_z_loss_spike_factor"]:
                    gate_violations.append(
                        f"Z_LOSS SPIKE {z_factor:.1f}x "
                        f"(>{thresholds['max_z_loss_spike_factor']}x threshold): "
                        f"{bl_z:.4f} → {ft_z:.4f}"
                    )

        # Gate 5: Loss regression > 10%
        if "loss" in summary:
            bl_loss = summary["loss"]["baseline"]
            ft_loss = summary["loss"]["finetuned"]
            if bl_loss > 0:
                loss_regression_pct = (ft_loss - bl_loss) / bl_loss * 100
                if loss_regression_pct > thresholds["max_loss_regression_pct"]:
                    gate_violations.append(
                        f"LOSS REGRESSION {loss_regression_pct:.1f}% "
                        f"(>{thresholds['max_loss_regression_pct']}% threshold): "
                        f"{bl_loss:.4f} → {ft_loss:.4f}"
                    )

        # Any gate violation = immediate FAIL
        if gate_violations:
            return {
                "verdict": "FAIL",
                "score": 0,
                "max_score": 0,
                "confidence": 1.0,
                "dimension_scores": {},
                "gate_violations": gate_violations,
                "description": f"Quality gate FAILED — {len(gate_violations)} violation(s): {'; '.join(gate_violations)}",
            }

        # ─── Phase 2: Scoring verdict (all gates passed) ─────────────
        scores = {
            "loss": 0,
            "perplexity": 0,
            "token_accuracy": 0,
            "multiple_choice": 0,
            "instruction_tuning": 0,
            "moe_health": 0,
        }

        # Score each dimension
        if "loss" in summary:
            scores["loss"] = 1 if summary["loss"]["improved"] else -1
        if "perplexity" in summary:
            scores["perplexity"] = 1 if summary["perplexity"]["improved"] else -1
        if "token_accuracy" in summary:
            scores["token_accuracy"] = 1 if summary["token_accuracy"]["improved"] else -1
        if "multiple_choice_accuracy" in summary:
            scores["multiple_choice"] = (
                1 if summary["multiple_choice_accuracy"]["improved"] else -1
            )

        # Instruction tuning: majority vote across sub-metrics
        it_keys = [k for k in summary if k.startswith("instruction_tuning_")]
        if it_keys:
            improved = sum(1 for k in it_keys if summary[k].get("improved"))
            worsened = len(it_keys) - improved
            scores["instruction_tuning"] = (
                1 if improved > worsened else (-1 if worsened > improved else 0)
            )

        total_score = sum(scores.values())
        max_score = sum(1 for v in scores.values() if v != 0)

        if total_score > 0:
            verdict = "PASS"
            confidence = total_score / max_score if max_score > 0 else 0
        elif total_score < 0:
            verdict = "FAIL"
            confidence = abs(total_score) / max_score if max_score > 0 else 0
        else:
            verdict = "INCONCLUSIVE"
            confidence = 0

        return {
            "verdict": verdict,
            "score": total_score,
            "max_score": max_score,
            "confidence": round(confidence, 2),
            "dimension_scores": scores,
            "description": self._verdict_description(verdict),
        }

    def _verdict_description(self, verdict: str) -> str:
        if verdict == "PASS":
            return "Fine-tuned model outperforms baseline across key metrics"
        elif verdict == "FAIL":
            return "Fine-tuned model underperforms baseline — review training"
        else:
            return "Insufficient signal to determine improvement"

    # ─── Helpers ────────────────────────────────────────────────────

    def _get_metric(self, results: Dict, metric: str) -> Optional[float]:
        """Extract a metric from results (handles nested structure)."""
        # Top-level (from run_eval)
        if metric in results:
            return results[metric]
        # Aggregate level (from run_all)
        if "aggregate" in results and metric in results["aggregate"]:
            return results["aggregate"][metric]
        return None

    def _get_benchmark(
        self, results: Dict, benchmark_type: str
    ) -> Optional[Dict]:
        """Extract a specific benchmark result."""
        # Direct (from run_all_benchmarks)
        if benchmark_type in results:
            return results[benchmark_type]
        # Nested under benchmarks key
        if "benchmarks" in results and benchmark_type in results["benchmarks"]:
            return results["benchmarks"][benchmark_type]
        # Per-dataset (check if any dataset is this benchmark type)
        if "per_dataset" in results:
            for ds_path, ds_result in results["per_dataset"].items():
                if benchmark_type in ds_path.lower():
                    return ds_result
        return None

    def _get_first_moe_metrics(self, results: Dict) -> Optional[Dict]:
        """Get MoE metrics from the first available dataset result."""
        if "per_dataset" in results:
            for ds_result in results["per_dataset"].values():
                if "moe_metrics" in ds_result and ds_result["moe_metrics"]:
                    return ds_result["moe_metrics"]
        if "moe_metrics" in results:
            return results["moe_metrics"]
        return None

    def _atomic_write(self, data: Dict, output_path: str):
        """Write JSON atomically (tempfile + rename)."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Write to temp file in same directory (atomic rename requires same fs)
        fd, tmp_path = tempfile.mkstemp(
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=2, default=str)
            os.rename(tmp_path, output_path)
        except Exception:
            # Clean up temp file on failure
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def to_markdown(self, report: Dict[str, Any]) -> str:
        """Generate a Markdown summary of the report."""
        lines = [
            "# Model Comparison Report",
            "",
            f"**Generated:** {report.get('generated_at', 'N/A')}",
            f"**Baseline:** {report['summary'].get('baseline_label', 'N/A')}",
            f"**Fine-tuned:** {report['summary'].get('finetuned_label', 'N/A')}",
            "",
            "## Verdict",
            "",
        ]

        verdict = report.get("verdict", {})
        emoji = {"PASS": "✅", "FAIL": "❌", "INCONCLUSIVE": "⚠️"}.get(
            verdict.get("verdict", "?"), "?"
        )
        lines.append(f"{emoji} **{verdict.get('verdict', 'N/A')}** "
                      f"(score: {verdict.get('score', 0)}/{verdict.get('max_score', 0)}, "
                      f"confidence: {verdict.get('confidence', 0):.0%})")
        lines.append("")

        # Summary metrics
        lines.append("## Key Metrics")
        lines.append("")
        lines.append("| Metric | Baseline | Fine-tuned | Delta | Status |")
        lines.append("|--------|----------|------------|-------|--------|")

        summary = report.get("summary", {})
        for key, val in summary.items():
            if isinstance(val, dict) and "baseline" in val:
                status = "✅" if val.get("improved") else "❌"
                delta = val.get("delta", 0)
                delta_str = f"{delta:+.4f}" if abs(delta) < 100 else f"{delta:+.1f}"
                lines.append(
                    f"| {key} | {val['baseline']} | {val['finetuned']} | "
                    f"{delta_str} | {status} |"
                )

        lines.append("")
        lines.append("## Delta Analysis")
        lines.append("")

        delta = report.get("delta_analysis", {})
        for section in ["key_improvements", "regressions", "recommendations"]:
            if delta.get(section):
                lines.append(f"### {section.replace('_', ' ').title()}")
                lines.append("")
                for item in delta[section]:
                    lines.append(f"- {item}")
                lines.append("")

        return "\n".join(lines)
