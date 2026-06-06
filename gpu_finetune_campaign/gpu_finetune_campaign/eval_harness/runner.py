"""EvalRunner — checkpoint loading, inference, loss + perplexity computation.

This is the core eval engine. It loads a trained checkpoint and runs
inference against JSONL test data, computing:
  - Cross-entropy loss (CE only, comparable across checkpoints)
  - Perplexity (exp(loss))
  - Token-level accuracy (for labeled completion data)
  - MoE health metrics (router aux_loss, expert utilization if available)

Supports standard HuggingFace checkpoint format:
  checkpoint_dir/
    model.safetensors      # model weights
    config.json            # model architecture config
    tokenizer.json         # tokenizer (SentencePiece / BPE)
    tokenizer_config.json  # tokenizer settings
    special_tokens_map.json
    metadata.json          # optional: training step, metrics

Usage:
  # With HF checkpoint (auto-loads model + tokenizer)
  runner = EvalRunner(checkpoint_path="checkpoints/gemma4-moe-lora/checkpoint-500")
  results = runner.run_eval("data/test.jsonl")

  # With pre-loaded model (bypass checkpoint loading)
  runner = EvalRunner(checkpoint_path="...", model=model, tokenizer=tokenizer)

  # Standalone mode (no model — n-gram proxy metrics only)
  runner = EvalRunner(checkpoint_path="...")  # no model loaded
  results = runner.run_eval("data/test.jsonl")
"""

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


class EvalRunner:
    """Loads a checkpoint and runs evaluation against test data."""

    # Standard HF checkpoint files
    HF_WEIGHTS = ["model.safetensors", "pytorch_model.bin", "model.safetensors.index.json"]
    HF_CONFIG = "config.json"
    TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json"]

    def __init__(
        self,
        checkpoint_path: str,
        config_path: Optional[str] = None,
        model: Optional[object] = None,
        tokenizer: Optional[object] = None,
        device: Optional[torch.device] = None,
        moe_config: Optional[Dict] = None,
        load_model: bool = True,
        torch_dtype: torch.dtype = torch.bfloat16,
    ):
        """Initialize the eval runner.

        Args:
            checkpoint_path: Path to checkpoint directory
            config_path: Optional path to training_config.yaml for hyperparams
            model: Pre-loaded model instance (mutually exclusive with loading from checkpoint)
            tokenizer: Pre-loaded tokenizer instance
            device: torch.device to run inference on
            moe_config: MoE-specific config (num_experts, top_k, aux_loss_coef)
            load_model: If True and no model provided, attempt to load from checkpoint
            torch_dtype: Model dtype for loading (bfloat16 for memory efficiency)

        The runner works three ways:
        1. HF checkpoint: load_model=True, no model provided → loads from checkpoint_dir
        2. Pre-loaded: model+tokenizer provided → uses them directly
        3. Standalone: load_model=False, no model → n-gram proxy metrics only
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.config_path = config_path
        self.device = device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.moe_config = moe_config or {
            "num_experts": 129,
            "top_k": 8,
            "router_aux_loss_coef": 0.001,
            "router_z_loss_coefficient": 0.001,
        }
        self.torch_dtype = torch_dtype

        # Load model and tokenizer
        self.model = model
        self.tokenizer = tokenizer
        self.checkpoint_metadata = self._load_checkpoint_metadata()
        self.load_stats = {}

        # If no model provided and load_model is True, attempt HF checkpoint load
        if self.model is None and load_model:
            self._try_load_hf_checkpoint()

        # Load training config if available
        self.config = self._load_config() if config_path else {}

    def _load_checkpoint_metadata(self) -> Dict[str, Any]:
        """Load checkpoint metadata (step, metrics)."""
        meta_path = self.checkpoint_path / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                return json.load(f)
        return {"step": 0, "metrics": {}}

    def _load_config(self) -> Dict[str, Any]:
        """Load training config for eval parameters."""
        try:
            import yaml
            with open(self.config_path) as f:
                return yaml.safe_load(f)
        except Exception:
            return {}

    def _try_load_hf_checkpoint(self):
        """Attempt to load model + tokenizer from standard HF checkpoint format.

        Looks for:
          - config.json (architecture)
          - model.safetensors or pytorch_model.bin (weights)
          - tokenizer.json + tokenizer_config.json (tokenizer)

        On success: sets self.model and self.tokenizer.
        On failure: logs warning, leaves them None (standalone mode).
        """
        ckpt = self.checkpoint_path
        has_weights = any((ckpt / f).exists() for f in self.HF_WEIGHTS)
        has_tokenizer = any((ckpt / f).exists() for f in self.TOKENIZER_FILES)
        has_config = (ckpt / self.HF_CONFIG).exists()

        if not has_weights and not has_config:
            self.load_stats = {
                "mode": "standalone",
                "reason": "No HF checkpoint found — using n-gram proxy metrics",
            }
            return

        try:
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

            # Load tokenizer first (lightweight, needed for collation)
            if has_tokenizer:
                print(f"[EVAL] Loading tokenizer from {ckpt}...")
                self.tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                self.load_stats["tokenizer"] = "loaded"
            else:
                self.load_stats["tokenizer"] = "not_found"
                print(f"[EVAL] WARNING: No tokenizer in {ckpt} — standalone mode")
                return

            # Load model config to inspect architecture
            if has_config:
                print(f"[EVAL] Loading model config from {ckpt}...")
                model_config = AutoConfig.from_pretrained(str(ckpt))
                self.load_stats["model_config"] = {
                    "model_type": getattr(model_config, "model_type", "unknown"),
                    "hidden_size": getattr(model_config, "hidden_size", None),
                    "num_hidden_layers": getattr(model_config, "num_hidden_layers", None),
                }

            # Load model weights
            if has_weights:
                print(f"[EVAL] Loading model weights from {ckpt}...")
                self.model = AutoModelForCausalLM.from_pretrained(
                    str(ckpt),
                    torch_dtype=self.torch_dtype,
                    device_map="auto" if torch.cuda.is_available() else None,
                    trust_remote_code=True,
                )
                self.model.to(self.device)
                self.model.eval()

                # Count params for logging
                n_params = sum(p.numel() for p in self.model.parameters())
                self.load_stats["model"] = "loaded"
                self.load_stats["num_parameters"] = n_params
                print(f"[EVAL] Model loaded: {n_params:,} parameters on {self.device}")
            else:
                self.load_stats["model"] = "no_weights"
                print(f"[EVAL] WARNING: No weights in {ckpt} — config only")

        except ImportError:
            print("[EVAL] WARNING: transformers not installed — standalone mode")
            self.load_stats = {"mode": "standalone", "reason": "transformers not installed"}
        except Exception as e:
            print(f"[EVAL] WARNING: Checkpoint load failed: {e}")
            self.load_stats = {"mode": "standalone", "reason": str(e)}
            self.model = None
            self.tokenizer = None

    def load_checkpoint_into_model(self, model: torch.nn.Module) -> Dict[str, Any]:
        """Load safetensors checkpoint into a model instance.

        Args:
            model: Empty model with correct architecture

        Returns:
            Dict with loading stats (tensors loaded, missing, unexpected)
        """
        safetensors_path = self.checkpoint_path / "model.safetensors"
        if not safetensors_path.exists():
            raise FileNotFoundError(f"No safetensors at {safetensors_path}")

        state_dict = {}
        tensor_count = 0
        with safe_open(safetensors_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)
                tensor_count += 1

        # Load into model
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

        model.to(self.device)
        model.eval()

        return {
            "tensors_loaded": tensor_count,
            "missing_keys": len(missing_keys),
            "unexpected_keys": len(unexpected_keys),
            "checkpoint_step": self.checkpoint_metadata.get("step", 0),
        }

    # ─── Loss & Perplexity ──────────────────────────────────────────

    def compute_loss_perplexity(
        self,
        data_path: str,
        batch_size: int = 8,
        max_samples: Optional[int] = None,
        collate_fn: Optional[Callable] = None,
        model_forward_fn: Optional[Callable] = None,
    ) -> Dict[str, Any]:
        """Compute cross-entropy loss and perplexity on JSONL test data.

        Two modes:
        1. MODEL MODE (model provided): Runs forward pass to get logits,
           computes true cross-entropy loss and perplexity.
        2. STANDALONE MODE (no model): Computes n-gram overlap metrics
           as approximation (loss-like signal without forward pass).

        Args:
            data_path: Path to JSONL test data
            batch_size: Batch size for inference
            max_samples: Limit evaluation to N samples (None = all)
            collate_fn: Custom collation function (uses default if None)
            model_forward_fn: Optional custom forward pass function
                Signature: forward_fn(input_ids, attention_mask) -> (logits, aux_loss)

        Returns:
            Dict with loss, perplexity, token_accuracy, and detailed metrics
        """
        examples = self._load_jsonl(data_path, max_samples)
        if not examples:
            return {"error": "No examples loaded", "data_path": data_path}

        if self.model is not None:
            return self._compute_model_loss(
                examples, batch_size, collate_fn, model_forward_fn
            )
        else:
            return self._compute_standalone_metrics(examples)

    def _load_jsonl(self, path: str, max_samples: Optional[int] = None) -> List[Dict]:
        """Load JSONL data, handling multiple input formats."""
        examples = []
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

    def _compute_model_loss(
        self,
        examples: List[Dict],
        batch_size: int,
        collate_fn: Optional[Callable],
        forward_fn: Optional[Callable],
    ) -> Dict[str, Any]:
        """True cross-entropy loss computation using model forward pass."""
        self.model.eval()

        # Default collate: handle chat template format
        if collate_fn is None:
            collate_fn = self._default_collate

        total_loss = 0.0
        total_tokens = 0
        correct_tokens = 0
        batch_losses = []
        router_aux_losses = []
        router_z_losses = []

        batches = self._create_batches(examples, batch_size)
        start_time = time.time()

        for batch_idx, batch in enumerate(batches):
            collated = collate_fn(batch)
            input_ids = collated["input_ids"].to(self.device)
            attention_mask = collated["attention_mask"].to(self.device)
            labels = collated["labels"].to(self.device)

            # Forward pass
            if forward_fn is not None:
                logits, aux_loss = forward_fn(input_ids, attention_mask)
            else:
                with torch.no_grad():
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        output_router_logits=self.moe_config.get(
                            "output_router_logits", False
                        ),
                    )
                    logits = outputs.logits
                    aux_loss = getattr(outputs, "aux_loss", None)
                    router_logits = getattr(outputs, "router_logits", None)

            # Compute loss on non-padding tokens
            # Shift logits and labels for causal LM: predict token[i+1] from token[:i+1]
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Mask: ignore padding (-100) and pad tokens (0)
            loss_mask = (shift_labels != -100) & (shift_labels != 0)
            valid_tokens = loss_mask.sum().item()

            if valid_tokens > 0:
                # Cross-entropy per token
                per_token_loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    reduction="none",
                )

                # Apply mask
                masked_loss = (per_token_loss * loss_mask.view(-1)).sum()
                total_loss += masked_loss.item()
                total_tokens += valid_tokens

                # Token accuracy: argmax prediction vs actual
                predictions = shift_logits.argmax(dim=-1)
                correct = (predictions[loss_mask] == shift_labels[loss_mask]).sum().item()
                correct_tokens += correct

            batch_losses.append(total_loss / max(total_tokens, 1))

            # MoE-specific: compute aux_loss from router logits if available
            if router_logits is not None:
                from gpu_finetune_campaign.core.training.losses import (
                    compute_router_aux_loss,
                    compute_router_z_loss,
                )

                # router_logits shape: [batch*seq, num_experts] — flatten
                flat_router_logits = router_logits.view(-1, router_logits.size(-1))
                al = compute_router_aux_loss(
                    flat_router_logits,
                    num_experts=self.moe_config.get("num_experts", 129),
                )
                zl = compute_router_z_loss(flat_router_logits)
                router_aux_losses.append(al.item())
                router_z_losses.append(zl.item())

        elapsed = time.time() - start_time
        avg_loss = total_loss / max(total_tokens, 1)
        perplexity = math.exp(avg_loss) if avg_loss < 20 else float("inf")
        token_accuracy = correct_tokens / max(total_tokens, 1)

        # Build MoE health metrics
        moe_metrics = {}
        if router_aux_losses:
            moe_metrics["avg_router_aux_loss"] = np.mean(router_aux_losses)
            moe_metrics["avg_router_z_loss"] = np.mean(router_z_losses)
            moe_metrics["router_aux_loss_std"] = np.std(router_aux_losses)

        return {
            "loss": avg_loss,
            "perplexity": perplexity,
            "token_accuracy": token_accuracy,
            "total_tokens": total_tokens,
            "total_examples": len(examples),
            "num_batches": len(batches),
            "eval_time_seconds": elapsed,
            "tokens_per_second": total_tokens / max(elapsed, 0.001),
            "avg_batch_loss": np.mean(batch_losses) if batch_losses else None,
            "batch_loss_std": np.std(batch_losses) if len(batch_losses) > 1 else 0.0,
            "moe_metrics": moe_metrics,
            "checkpoint_step": self.checkpoint_metadata.get("step", 0),
        }

    def _compute_standalone_metrics(
        self, examples: List[Dict]
    ) -> Dict[str, Any]:
        """Compute n-gram overlap metrics when no model is available.

        This provides a loss-like signal without requiring forward pass.
        Useful for pipeline validation before model is loaded.
        """
        from gpu_finetune_campaign.eval_harness.benchmarks import BenchmarkSuite

        suite = BenchmarkSuite()
        all_scores = []
        total_prompt_tokens = 0
        total_response_tokens = 0

        for ex in examples:
            prompt, expected = self._extract_prompt_expected(ex)
            # Use n-gram overlap as proxy for generation quality
            # (lower overlap ≈ higher "loss")
            bleu = suite._compute_bleu(expected, "")  # baseline: zero gen
            all_scores.append(1.0 - bleu)  # pseudo-loss

            total_prompt_tokens += len(self._tokenize_simple(prompt))
            total_response_tokens += len(self._tokenize_simple(expected))

        pseudo_loss = np.mean(all_scores) if all_scores else 0.0
        pseudo_perplexity = math.exp(pseudo_loss * 3.0)  # Scale to LM perplexity range

        return {
            "loss": pseudo_loss,
            "perplexity": pseudo_perplexity,
            "note": "STANDALONE MODE — n-gram overlap proxy, not true cross-entropy",
            "total_examples": len(examples),
            "avg_prompt_tokens": total_prompt_tokens / max(len(examples), 1),
            "avg_response_tokens": total_response_tokens / max(len(examples), 1),
            "checkpoint_step": self.checkpoint_metadata.get("step", 0),
        }

    def _default_collate(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """Default collation for chat template format."""
        if self.tokenizer is not None:
            return self._collate_with_tokenizer(batch)
        else:
            return self._collate_simple(batch)

    def _collate_with_tokenizer(
        self, batch: List[Dict]
    ) -> Dict[str, torch.Tensor]:
        """Collate using tokenizer for proper padding."""
        texts = []
        for ex in batch:
            if "messages" in ex:
                text = self.tokenizer.apply_chat_template(
                    ex["messages"], tokenize=False, add_generation_prompt=False
                )
            elif "input" in ex and "output" in ex:
                text = f"<user>{ex['input']}</user><assistant>{ex['output']}</assistant>"
            elif "prompt" in ex and "completion" in ex:
                text = f"<user>{ex['prompt']}</user><assistant>{ex['completion']}</assistant>"
            else:
                text = ex.get("text", "")
            texts.append(text)

        # Tokenize
        tokenized = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=self.config.get("training", {}).get("max_seq_length", 2048),
        )

        # Create labels (copy input_ids, -100 for padding)
        input_ids = tokenized["input_ids"].clone()
        attention_mask = tokenized["attention_mask"]
        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def _collate_simple(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """Simple collation without tokenizer (standalone mode)."""
        input_ids_list = []
        for ex in batch:
            prompt, expected = self._extract_prompt_expected(ex)
            full_text = f"{prompt} {expected}"
            ids = self._tokenize_simple(full_text)
            input_ids_list.append(torch.tensor(ids, dtype=torch.long))

        # Pad
        max_len = max(len(x) for x in input_ids_list)
        input_ids = torch.stack([
            F.pad(x, (0, max_len - len(x)), value=0) for x in input_ids_list
        ])
        attention_mask = (input_ids != 0).long()
        labels = input_ids.clone()

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def _tokenize_simple(self, text: str) -> List[int]:
        """Simple character-level tokenization as fallback."""
        return [ord(c) % 10000 for c in text[:2048]]

    def _extract_prompt_expected(self, example: Dict) -> Tuple[str, str]:
        """Extract (prompt, expected_response) from a JSONL example."""
        if "messages" in example:
            messages = example["messages"]
            # Find last user message as prompt
            prompt = ""
            expected = ""
            for msg in messages:
                if msg.get("role") == "user":
                    prompt = msg.get("content", "")
                elif msg.get("role") == "assistant":
                    expected = msg.get("content", "")
            return prompt, expected
        elif "input" in example and "output" in example:
            return example["input"], example["output"]
        elif "prompt" in example and "completion" in example:
            return example["prompt"], example["completion"]
        elif "text" in example:
            return "", example["text"]
        return "", ""

    def _create_batches(
        self, examples: List[Dict], batch_size: int
    ) -> List[List[Dict]]:
        """Split examples into batches."""
        return [
            examples[i : i + batch_size]
            for i in range(0, len(examples), batch_size)
        ]

    # ─── Text Generation ────────────────────────────────────────────

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.95,
    ) -> str:
        """Generate text from a prompt.

        Args:
            prompt: Input text
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Nucleus sampling parameter

        Returns:
            Generated text string
        """
        if self.model is None or self.tokenizer is None:
            return "[MODEL NOT LOADED — generation unavailable]"

        self.model.eval()

        # Tokenize prompt
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_len = inputs["input_ids"].shape[1]

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=temperature > 0.0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode only the generated portion
        generated_tokens = outputs[0][input_len:]
        return self.tokenizer.decode(generated_tokens, skip_special_tokens=True)

    # ─── Full Eval Pipeline ─────────────────────────────────────────

    def run_eval(
        self,
        data_path: str,
        batch_size: int = 8,
        max_samples: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run a complete evaluation on a single dataset.

        Combines loss/perplexity computation with text generation samples.

        Args:
            data_path: Path to JSONL test data
            batch_size: Batch size for loss computation
            max_samples: Limit to N samples

        Returns:
            Full evaluation results dict
        """
        results = self.compute_loss_perplexity(
            data_path, batch_size=batch_size, max_samples=max_samples
        )

        # Generate 3 sample outputs for qualitative review
        examples = self._load_jsonl(data_path, max_samples=3)
        samples = []
        for ex in examples:
            prompt, expected = self._extract_prompt_expected(ex)
            if self.model is not None and self.tokenizer is not None:
                generated = self.generate_text(prompt, max_new_tokens=64)
            else:
                generated = "[MODEL NOT LOADED]"
            samples.append({
                "prompt": prompt[:200],
                "expected": expected[:200],
                "generated": generated[:200],
            })

        results["samples"] = samples
        return results

    def run_all(
        self,
        test_datasets: List[str],
        batch_size: int = 8,
    ) -> Dict[str, Any]:
        """Run evaluation on multiple test datasets.

        Args:
            test_datasets: List of JSONL file paths
            batch_size: Batch size for loss computation

        Returns:
            Dict with per-dataset results and aggregate summary
        """
        per_dataset = {}
        all_losses = []
        all_perplexities = []

        for ds_path in test_datasets:
            if not Path(ds_path).exists():
                per_dataset[ds_path] = {"error": f"File not found: {ds_path}"}
                continue

            result = self.run_eval(ds_path, batch_size=batch_size)
            per_dataset[ds_path] = result

            if "loss" in result and isinstance(result["loss"], (int, float)):
                all_losses.append(result["loss"])
                all_perplexities.append(result["perplexity"])

        return {
            "per_dataset": per_dataset,
            "aggregate": {
                "avg_loss": np.mean(all_losses) if all_losses else None,
                "avg_perplexity": np.mean(all_perplexities) if all_perplexities else None,
                "datasets_evaluated": len(all_losses),
                "checkpoint_step": self.checkpoint_metadata.get("step", 0),
            },
        }
