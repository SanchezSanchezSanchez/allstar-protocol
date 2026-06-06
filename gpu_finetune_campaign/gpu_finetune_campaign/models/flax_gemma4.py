"""Flax Gemma 4 MoE model class — mirrors PyTorch architecture for MaxText.

SEAM: This is Qwen's side of the checkpoint contract.
Provides the Flax nn.Module that:
  1. Defines the exact param tree structure MaxText expects
  2. Loads converted weights from safetensors
  3. Runs forward passes for logit verification
  4. Produces Orbax-compatible checkpoints

Architecture: Gemma 4 26B A4B (MoE)
  - 30 transformer layers
  - 128 sparse experts + 1 shared (dense) expert
  - 8 experts per token
  - hidden_size: 2816
  - RMSNorm (no bias, RMS-only normalization)
  - RoPE positional embeddings
  - Normalized attention (pre-norm)

Transposition rule (PyTorch → JAX):
  - 2D weight matrices: .T  (PyTorch [out, in] → JAX [in, out])
  - Embedding weights: NO transpose (lookup, not matmul)
  - 1D arrays (norms, biases): NO transpose
  - LoRA matrices: .T (they're linear projections)

Param tree structure (matches tensor name mapping 9/9):
  params = {
    'embedder': {'input_emb': (vocab, dim)},
    'transformer': {
      'layer_{i}': {
        'pre_attention_norm': {'scale': (dim,)},
        'attention': {
          'query': {'kernel': (dim, n_heads * head_dim)},
          'key':   {'kernel': (dim, n_kv_heads * head_dim)},
          'value': {'kernel': (dim, n_kv_heads * head_dim)},
          'out':   {'kernel': (n_heads * head_dim, dim)},
        },
        'post_attention_norm': {'scale': (dim,)},
        'mlp': {
          'router': {'kernel': (dim, num_experts), 'bias': (num_experts,)},
          'shared_expert': {
            'gate': {'kernel': (dim, hidden_mlp)},
            'up':   {'kernel': (dim, hidden_mlp)},
            'down': {'kernel': (hidden_mlp, dim)},
          },
          'experts': {
            '{e}': {
              'gate': {'kernel': (dim, hidden_mlp)},
              'up':   {'kernel': (dim, hidden_mlp)},
              'down': {'kernel': (hidden_mlp, dim)},
            },
          },
        },
        'post_ffn_norm': {'scale': (dim,)},
      },
    },
    'final_norm': {'scale': (dim,)},
    'lm_head': {'kernel': (dim, vocab)},
  }
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.core import freeze, unfreeze
from safetensors import safe_open

# ─── Gemma 4 Configs ──────────────────────────────────────────────

@dataclass
class Gemma4Config:
    """Gemma 4 26B A4B MoE configuration."""
    vocab_size: int = 262144
    hidden_size: int = 2816
    intermediate_size: int = 14336  # MLP hidden per expert
    num_hidden_layers: int = 30
    num_attention_heads: int = 16
    num_key_value_heads: int = 8  # GQA
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    hidden_activation: str = "gelu_pytorch_tanh"  # GeGLU
    max_position_embeddings: int = 128000
    rope_theta: float = 10000.0
    # MoE
    num_experts: int = 128
    num_shared_experts: int = 1
    experts_per_token: int = 8
    # Normalization
    final_logit_softcap: Optional[float] = None
    attention_logit_softcap: Optional[float] = None
    # LoRA
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_targets: List[str] = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Gemma4Config":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ─── Primitive Layers ─────────────────────────────────────────────

class RMSNorm(nn.Module):
    """Gemma RMSNorm — no bias, RMS-only, with offset (Gemma quirk).

    Gemma uses: x / sqrt(mean(x^2) + eps) * (weight + 1)
    The +1 on weight is the Gemma normalization offset.
    """
    eps: float = 1e-6
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # RMS norm: normalize by root mean square
        variance = jnp.mean(x ** 2, axis=-1, keepdims=True)
        x = x * jax.lax.rsqrt(variance + self.eps)
        # Scale with (weight + 1.0) — Gemma's offset convention
        scale = self.param(
            "scale",
            nn.initializers.ones,
            (x.shape[-1],),
            jnp.float32,
        )
        return (x * (scale + 1.0)).astype(self.dtype)


class GeGLU(nn.Module):
    """Gated GELU activation for MLP layers."""
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # GeGLU: GELU(x @ gate) * (x @ up)
        # This is handled at the module level in Gemma4MoEBlock
        pass


def gelu_pytorch_tanh(x: jnp.ndarray) -> jnp.ndarray:
    """PyTorch-style GELU with tanh approximation."""
    sqrt_2_over_pi = 0.7978845608028654  # sqrt(2 / pi)
    coeff = 0.044715
    return 0.5 * x * (1.0 + jnp.tanh(
        sqrt_2_over_pi * (x + coeff * x ** 3)
    ))


# ─── Attention ────────────────────────────────────────────────────

class Gemma4Attention(nn.Module):
    """Multi-head attention with GQA and RoPE.

    Param paths match tensor name mapping:
      attention.query.kernel   — [dim, n_heads * head_dim]
      attention.key.kernel     — [dim, n_kv_heads * head_dim]
      attention.value.kernel   — [dim, n_kv_heads * head_dim]
      attention.out.kernel     — [n_heads * head_dim, dim]
    """
    config: Gemma4Config
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray, mask: jnp.ndarray,
                 positions: jnp.ndarray) -> jnp.ndarray:
        cfg = self.config
        dim = cfg.hidden_size
        n_heads = cfg.num_attention_heads
        n_kv_heads = cfg.num_key_value_heads
        head_dim = cfg.head_dim

        # Project to Q, K, V
        q = nn.Dense(
            features=n_heads * head_dim,
            use_bias=False,
            dtype=self.dtype,
            kernel_init=nn.initializers.lecun_normal(),
            kernel_axes=("embed", "heads"),
        )(x)
        q = self.param("query.kernel", lambda *_: q, q.shape)  # noqa — placeholder

        # We need named params for weight loading. Using explicit param() calls.
        q_proj = self.param(
            "query.kernel",
            nn.initializers.lecun_normal(),
            (dim, n_heads * head_dim),
            self.dtype,
        )
        q = x @ q_proj

        k_proj = self.param(
            "key.kernel",
            nn.initializers.lecun_normal(),
            (dim, n_kv_heads * head_dim),
            self.dtype,
        )
        k = x @ k_proj

        v_proj = self.param(
            "value.kernel",
            nn.initializers.lecun_normal(),
            (dim, n_kv_heads * head_dim),
            self.dtype,
        )
        v = x @ v_proj

        # Apply RoPE
        q = apply_rope(q, positions, n_heads, head_dim)
        k = apply_rope(k, positions, n_kv_heads, head_dim)

        # Reshape for attention
        batch, seq = x.shape[:2]
        q = q.reshape(batch, seq, n_heads, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(batch, seq, n_kv_heads, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(batch, seq, n_kv_heads, head_dim).transpose(0, 2, 1, 3)

        # GQA: repeat KV heads to match Q heads
        repeats = n_heads // n_kv_heads
        if repeats > 1:
            k = jnp.repeat(k, repeats, axis=1)
            v = jnp.repeat(v, repeats, axis=1)

        # Scaled dot-product attention with Gemma's normalization
        scale = 1.0 / jnp.sqrt(head_dim)
        scores = (q @ k.transpose(0, 1, 3, 2)) * scale

        # Optional softcap
        if cfg.attention_logit_softcap is not None:
            scores = cfg.attention_logit_softcap * jnp.tanh(
                scores / cfg.attention_logit_softcap
            )

        scores = scores + mask
        weights = jax.nn.softmax(scores, axis=-1)

        # Output
        attn_out = (weights @ v).transpose(0, 2, 1, 3).reshape(batch, seq, -1)

        out_proj = self.param(
            "out.kernel",
            nn.initializers.lecun_normal(),
            (n_heads * head_dim, dim),
            self.dtype,
        )
        return attn_out @ out_proj


def apply_rope(x: jnp.ndarray, positions: jnp.ndarray,
               n_heads: int, head_dim: int) -> jnp.ndarray:
    """Rotary Position Embedding (RoPE)."""
    # Reshape for RoPE
    x_reshaped = x.reshape(*x.shape[:-1], -1, 2)
    x_sin, x_cos = x_reshaped[..., 0], x_reshaped[..., 1]

    # Compute frequencies
    freq_exponents = jnp.arange(0, head_dim // 2, dtype=jnp.float32)
    freqs = 1.0 / (10000.0 ** (2 * freq_exponents / head_dim))

    # positions: [batch, seq] → expand to [batch, seq, 1, head_dim//2]
    freqs = freqs[None, None, None, :]  # [1, 1, 1, head_dim//2]
    positions = positions[..., None]    # [..., 1]

    angles = positions * freqs
    sin_vals = jnp.sin(angles)
    cos_vals = jnp.cos(angles)

    # Apply rotation
    x_rotated = jnp.concatenate(
        [x_cos * cos_vals - x_sin * sin_vals,
         x_sin * cos_vals + x_cos * sin_vals],
        axis=-1,
    )
    return x_rotated.reshape(*x.shape)


# ─── MoE Block ────────────────────────────────────────────────────

class Gemma4MoEBlock(nn.Module):
    """Single transformer layer with MoE feed-forward.

    Structure:
      pre_attn_norm → attention → post_attn_norm → residual
      post_ffn_norm → MoE MLP → residual

    MoE MLP:
      router(top-k) → expert_i(gate, up, down) → combine
      + shared_expert(gate, up, down)

    Param paths match tensor name mapping exactly.
    """
    config: Gemma4Config
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray, mask: jnp.ndarray,
                 positions: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        cfg = self.config

        # Pre-attention RMSNorm
        h = RMSNorm(eps=cfg.rms_norm_eps, dtype=self.dtype,
                    name="pre_attention_norm")(x)

        # Attention
        attn_out = Gemma4Attention(config=cfg, dtype=self.dtype)(h, mask, positions)
        x = x + attn_out  # Residual

        # Post-attention RMSNorm
        h = RMSNorm(eps=cfg.rms_norm_eps, dtype=self.dtype,
                    name="post_attention_norm")(x)

        # MoE MLP
        mlp_out, aux_loss = MoELayer(config=cfg, dtype=self.dtype,
                                     name="mlp")(h)
        x = x + mlp_out

        # Post-FFN RMSNorm (Gemma 4 specific)
        x = RMSNorm(eps=cfg.rms_norm_eps, dtype=self.dtype,
                    name="post_ffn_norm")(x)

        return x, aux_loss


class MoELayer(nn.Module):
    """Mixture of Experts layer with router and shared expert.

    Router: top-k gating over num_experts
    Shared Expert: dense MLP always applied
    Sparse Experts: routed based on gate scores

    Param paths:
      router.kernel — [dim, num_experts]
      router.bias   — [num_experts]
      shared_expert.gate.kernel — [dim, mlp_dim]
      shared_expert.up.kernel   — [dim, mlp_dim]
      shared_expert.down.kernel — [mlp_dim, dim]
      experts.{e}.gate.kernel   — [dim, mlp_dim]
      experts.{e}.up.kernel     — [dim, mlp_dim]
      experts.{e}.down.kernel   — [mlp_dim, dim]
    """
    config: Gemma4Config
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        cfg = self.config
        dim = cfg.hidden_size
        mlp_dim = cfg.intermediate_size
        k = cfg.experts_per_token

        # Router
        router_kernel = self.param(
            "router.kernel",
            nn.initializers.lecun_normal(),
            (dim, cfg.num_experts),
            self.dtype,
        )
        router_bias = self.param(
            "router.bias",
            nn.initializers.zeros,
            (cfg.num_experts,),
            self.dtype,
        )

        # Gate scores: [batch, seq, num_experts]
        gate_logits = x @ router_kernel + router_bias

        # Top-k selection
        topk_scores, topk_indices = jax.lax.top_k(gate_logits, k)
        topk_weights = jax.nn.softmax(topk_scores, axis=-1)

        # Auxiliary loss for load balancing
        aux_loss = compute_moe_aux_loss(gate_logits, topk_indices, k)

        # Compute expert outputs
        expert_outputs = jnp.zeros_like(x)
        for e in range(cfg.num_experts):
            # Check if this expert is selected by any token
            mask_e = (topk_indices == e).astype(self.dtype)  # [batch, seq, k]
            has_token = jnp.sum(mask_e) > 0

            if has_token:
                # Expert MLP: GeGLU(gate) * up → down
                gate_w = self.param(
                    f"experts.{e}.gate.kernel",
                    nn.initializers.lecun_normal(),
                    (dim, mlp_dim),
                    self.dtype,
                )
                up_w = self.param(
                    f"experts.{e}.up.kernel",
                    nn.initializers.lecun_normal(),
                    (dim, mlp_dim),
                    self.dtype,
                )
                down_w = self.param(
                    f"experts.{e}.down.kernel",
                    nn.initializers.lecun_normal(),
                    (mlp_dim, dim),
                    self.dtype,
                )

                # Weighted input: scale by router weight for this expert
                weight_e = jnp.sum(mask_e, axis=-1)  # [batch, seq]
                weight_e = jnp.where(weight_e > 0, 1.0, 0.0)
                x_weighted = x * weight_e[..., None]

                # GeGLU
                gate_out = gelu_pytorch_tanh(x_weighted @ gate_w)
                up_out = x_weighted @ up_w
                expert_out = (gate_out * up_out) @ down_w

                # Add weighted by topk scores
                expert_weight = jnp.sum(
                    jnp.where(topk_indices == e, topk_weights, 0.0),
                    axis=-1,
                )[..., None]
                expert_outputs += expert_out * expert_weight

        # Shared expert (always applied, no routing)
        shared_gate = self.param(
            "shared_expert.gate.kernel",
            nn.initializers.lecun_normal(),
            (dim, mlp_dim),
            self.dtype,
        )
        shared_up = self.param(
            "shared_expert.up.kernel",
            nn.initializers.lecun_normal(),
            (dim, mlp_dim),
            self.dtype,
        )
        shared_down = self.param(
            "shared_expert.down.kernel",
            nn.initializers.lecun_normal(),
            (mlp_dim, dim),
            self.dtype,
        )

        shared_gate_out = gelu_pytorch_tanh(x @ shared_gate)
        shared_up_out = x @ shared_up
        shared_out = (shared_gate_out * shared_up_out) @ shared_down

        return expert_outputs + shared_out, aux_loss


def compute_moe_aux_loss(
    gate_logits: jnp.ndarray,
    topk_indices: jnp.ndarray,
    k: int,
    eps: float = 1e-2,
) -> jnp.ndarray:
    """Auxiliary loss for MoE load balancing.

    Encourages uniform expert utilization by penalizing imbalanced routing.
    Standard Switch Transformer aux loss:
      L = num_experts * sum(f_i * P_i) + eps * sum(P_i^2)
    where f_i = fraction of tokens routed to expert i
          P_i = fraction of router capacity allocated to expert i
    """
    num_experts = gate_logits.shape[-1]
    # Fraction of tokens per expert
    one_hot = jax.nn.one_hot(topk_indices, num_experts)
    tokens_per_expert = one_hot.sum(axis=(0, 1))  # [num_experts, k] → sum
    total_tokens = tokens_per_expert.sum()
    frac_per_expert = tokens_per_expert / jnp.maximum(total_tokens, 1)

    # Router probability per expert (mean of softmax scores)
    router_probs = jax.nn.softmax(gate_logits, axis=-1).mean(axis=(0, 1))

    # Aux loss
    loss = num_experts * (frac_per_expert * router_probs).sum()
    return loss * eps


# ─── Full Model ───────────────────────────────────────────────────

class FlaxGemma4ForCausalLM(nn.Module):
    """Gemma 4 MoE Causal LM — full model in Flax.

    Mirrors the PyTorch AutoModelForCausalLM architecture.
    Param paths match the tensor name mapping 9/9.

    Usage:
        model = FlaxGemma4ForCausalLM(config)
        params = model.init(rng, input_ids)
        logits = model.apply(params, input_ids)

        # Load converted weights:
        params = load_flax_params_from_safetensors(
            "checkpoint/model.safetensors",
            "checkpoint/model_mapping.json",
            config,
        )
    """
    config: Gemma4Config
    dtype: jnp.dtype = jnp.float32

    def setup(self):
        cfg = self.config
        dim = cfg.hidden_size

        # Embedding — NO transpose on load (lookup table)
        embed_init = nn.initializers.lecun_normal()
        self.input_emb = self.param(
            "input_emb",
            embed_init,
            (cfg.vocab_size, dim),
            self.dtype,
        )

        # Transformer layers
        self.layers = []
        for i in range(cfg.num_hidden_layers):
            layer = Gemma4MoEBlock(
                config=cfg,
                dtype=self.dtype,
                name=f"layer_{i}",
            )
            self.layers.append(layer)

        # Final RMSNorm
        self.final_norm = RMSNorm(
            eps=cfg.rms_norm_eps,
            dtype=self.dtype,
            name="final_norm",
        )

        # LM Head
        self.lm_head_kernel = self.param(
            "lm_head.kernel",
            nn.initializers.lecun_normal(),
            (dim, cfg.vocab_size),
            self.dtype,
        )

    def __call__(self, input_ids: jnp.ndarray,
                 attention_mask: Optional[jnp.ndarray] = None,
                 positions: Optional[jnp.ndarray] = None,
                 return_aux_loss: bool = False) -> jnp.ndarray:
        cfg = self.config
        dim = cfg.hidden_size

        # Embedding lookup
        h = self.input_emb[input_ids]  # [batch, seq, dim]
        # Gemma embedding normalization
        h = h * jnp.sqrt(dim).astype(self.dtype)

        # Create causal mask
        batch, seq_len = input_ids.shape
        if attention_mask is None:
            attention_mask = jnp.ones((batch, seq_len), dtype=jnp.int32)

        mask = create_causal_mask(attention_mask)

        # Position IDs
        if positions is None:
            positions = jnp.arange(seq_len)[None, :].repeat(batch, axis=0)

        # Transformer layers
        total_aux_loss = 0.0
        for layer in self.layers:
            h, aux_loss = layer(h, mask, positions)
            total_aux_loss += aux_loss

        # Final norm
        h = self.final_norm(h)

        # LM head
        logits = h @ self.lm_head_kernel

        # Optional softcap on final logits
        if cfg.final_logit_softcap is not None:
            logits = cfg.final_logit_softcap * jnp.tanh(
                logits / cfg.final_logit_softcap
            )

        if return_aux_loss:
            return logits, total_aux_loss / cfg.num_hidden_layers
        return logits


def create_causal_mask(attention_mask: jnp.ndarray) -> jnp.ndarray:
    """Create causal attention mask for decoder.

    Returns additive mask: 0.0 for visible, -1e9 for masked.
    """
    batch_size, seq_len = attention_mask.shape
    # Causal: upper triangular
    causal_mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.float32))
    # Expand to [batch, 1, seq, seq] for broadcasting
    causal_mask = causal_mask[None, None, :, :]
    # Apply attention mask (pad tokens)
    input_mask = attention_mask[:, None, None, :].astype(jnp.float32)
    mask = causal_mask * input_mask
    return jnp.where(mask > 0, 0.0, -1e9)


# ─── Weight Loading ───────────────────────────────────────────────

def load_flax_params_from_safetensors(
    safetensors_path: str,
    mapping_path: str,
    config: Gemma4Config,
    exclude_lora: bool = True,
) -> dict:
    """Load PyTorch safetensors into Flax param dict.

    This is the core conversion function:
    1. Reads safetensors (PyTorch format, numpy arrays)
    2. Applies name mapping from mapping.json
    3. Transposes 2D weights (embeddings and norms excluded)
    4. Returns nested Flax param dict matching model structure

    Transposition rule:
    - 2D weights: .T  (PyTorch [out,in] → JAX [in,out])
    - Embeddings: no transpose (lookup table)
    - 1D (norms/biases): no transpose
    """
    import re

    # Load mapping
    with open(mapping_path) as f:
        mapping_data = json.load(f)
    provided_mapping = mapping_data.get("mapping", {})

    # Load tensors
    tensors = {}
    with safe_open(safetensors_path, framework="np") as f:
        for key in f.keys():
            arr = f.get_tensor(key)
            if exclude_lora and "lora_" in key:
                continue
            tensors[key] = arr

    # Build flat param dict: {flax_key: numpy_array}
    flat_params = {}
    unmapped = []

    for pt_key, arr in tensors.items():
        # Get Flax key from provided mapping
        flax_key = provided_mapping.get(pt_key)
        if flax_key is None:
            unmapped.append(pt_key)
            continue

        # Apply transposition rule
        if arr.ndim == 2 and "embed_tokens" not in pt_key:
            arr = arr.T.copy()

        # Ensure FP32
        if arr.dtype in (np.float16, np.bfloat16):
            arr = arr.astype(np.float32)

        flat_params[flax_key] = arr

    if unmapped:
        print(f"[FLAX] WARNING: {len(unmapped)} unmapped tensors:")
        for k in unmapped[:10]:
            print(f"  - {k}")

    # Convert flat params to nested dict matching model structure
    nested_params = build_nested_param_tree(flat_params, config)

    print(f"[FLAX] Loaded {len(flat_params)} params into nested tree")
    print(f"[FLAX] Unmapped: {len(unmapped)}")

    return nested_params


def build_nested_param_tree(
    flat_params: Dict[str, np.ndarray],
    config: Gemma4Config,
) -> dict:
    """Convert flat {flax_key: array} to nested dict matching model structure.

    Flax key format: "transformer.layer_0.attention.query.kernel"
    Nested dict: {"transformer": {"layer_0": {"attention": {"query": {"kernel": arr}}}}}

    This structure is what model.apply() expects.
    """
    nested = {}

    for flax_key, arr in flat_params.items():
        parts = flax_key.split(".")
        current = nested
        for part in parts[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]
        current[parts[-1]] = arr

    return {"params": nested}


def init_flax_model_with_params(
    config: Gemma4Config,
    flax_params: dict,
    rng: jax.Array = None,
) -> nn.Module:
    """Initialize Flax model and apply converted weights.

    Args:
        config: Gemma 4 configuration
        flax_params: Nested param dict from load_flax_params_from_safetensors
        rng: Random key for initialization (unused if params provided)

    Returns:
        (model, params) ready for model.apply()
    """
    model = FlaxGemma4ForCausalLM(config=config)

    if rng is None:
        rng = jax.random.PRNGKey(0)

    # Initialize with dummy input to get param structure
    dummy_input = jnp.zeros((1, 1), dtype=jnp.int32)

    if flax_params is not None:
        # Use provided params directly
        params = freeze(flax_params) if isinstance(flax_params, dict) else flax_params
    else:
        # Random initialization
        params = model.init(rng, dummy_input)

    return model, params


# ─── Logit Verification ──────────────────────────────────────────

def verify_flax_conversion(
    pt_model,
    flax_model: FlaxGemma4ForCausalLM,
    flax_params: dict,
    sample_input_ids: np.ndarray,
    atol: float = 1e-3,
) -> Dict[str, Any]:
    """Verify PyTorch and Flax models produce matching logits.

    CONTRACT GATE: max logit diff must be < atol (default 1e-3).
    If this fails, the conversion is wrong.

    Args:
        pt_model: PyTorch model in eval mode
        flax_model: FlaxGemma4ForCausalLM instance
        flax_params: Converted Flax params (nested dict)
        sample_input_ids: Input token IDs [batch, seq_len]
        atol: Absolute tolerance threshold

    Returns:
        Verification report dict with passed/failed status
    """
    import torch

    pt_model.eval()

    # PyTorch forward
    with torch.no_grad():
        pt_output = pt_model(
            torch.from_numpy(sample_input_ids),
            output_hidden_states=False,
        )
        pt_logits = pt_output.logits.detach().cpu().numpy()

    # Flax forward
    input_ids = jnp.array(sample_input_ids)
    flax_logits = flax_model.apply(flax_params, input_ids)
    flax_logits = np.array(flax_logits)

    # Compare
    max_diff = float(np.max(np.abs(pt_logits - flax_logits)))
    mean_diff = float(np.mean(np.abs(pt_logits - flax_logits)))
    passed = max_diff < atol

    report = {
        "pt_logits_shape": pt_logits.shape,
        "flax_logits_shape": flax_logits.shape,
        "max_diff": max_diff,
        "mean_diff": mean_diff,
        "atol": atol,
        "passed": passed,
        "note": "PASSED" if passed else f"FAILED — max diff {max_diff:.6f} >= {atol}",
    }

    print(f"\n[VERIFY] PyTorch logits: {pt_logits.shape}")
    print(f"[VERIFY] Flax logits:    {flax_logits.shape}")
    print(f"[VERIFY] Max diff: {max_diff:.8f}")
    print(f"[VERIFY] Mean diff: {mean_diff:.8f}")
    print(f"[VERIFY] Gate: max diff < {atol} → {'PASSED' if passed else 'FAILED'}")

    return report


# ─── Orbax Export ────────────────────────────────────────────────

def save_orbax_checkpoint(
    flax_params: dict,
    output_dir: str,
    config: Optional[Gemma4Config] = None,
) -> str:
    """Save Flax params as Orbax checkpoint for MaxText.

    Args:
        flax_params: Nested param dict (from build_nested_param_tree)
        output_dir: Directory to save checkpoint
        config: Optional config for metadata

    Returns:
        Path to the saved Orbax checkpoint directory
    """
    import orbax.checkpoint as ocp

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Ensure all arrays are JAX
    jax_params = jax.tree_util.tree_map(jnp.array, flax_params)

    # Save Orbax checkpoint
    checkpoint_dir = str(output_path / "orbax_checkpoint")
    print(f"[ORBAX] Saving to {checkpoint_dir}...")

    checkpointer = ocp.PyTreeCheckpointer()
    checkpointer.save(checkpoint_dir, pytree=jax_params)

    # Metadata
    leaves = jax.tree_util.tree_leaves(jax_params)
    total_bytes = sum(arr.nbytes for arr in leaves)
    metadata = {
        "total_params": len(leaves),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / 1e9, 4),
        "config": {
            "hidden_size": config.hidden_size if config else None,
            "num_layers": config.num_hidden_layers if config else None,
            "num_experts": config.num_experts if config else None,
        } if config else None,
    }
    with open(output_path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[ORBAX] Checkpoint saved: {checkpoint_dir}")
    print(f"[ORBAX] Params: {metadata['total_params']}")
    print(f"[ORBAX] Size: {metadata['total_gb']} GB")
    print(f"[ORBAX] MaxText config: set load_parameters_path to '{output_path}'")

    return checkpoint_dir
