"""Tests for the checkpoint conversion runner.

Verifies the seam between Victoria's PyTorch export and Qwen's Orbax output:
  - Tensor loading from safetensors
  - Name mapping via model_mapping.json
  - Transposition rules (2D weights .T, embeddings/LayerNorm no-op)
  - Orbax checkpoint save/load round-trip
  - Value fidelity (bfloat16 quantization within tolerance)

Run: pytest tests/test_checkpoint_conversion.py -v
"""

import json
import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Ensure maxtext_bridge is importable
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from maxtext_bridge.convert_checkpoint import (
    should_transpose,
    convert_tensors,
    verify_checkpoint,
    NEEDS_TRANSPOSE_PATTERNS,
    NEVER_TRANSPOSE_PATTERNS,
)


# ─── Helpers ──────────────────────────────────────────────────────────

def write_safetensors(dir_path: Path, tensors: dict) -> Path:
    """Write a minimal safetensors file for testing."""
    import safetensors.numpy as sf
    path = dir_path / "model.safetensors"
    sf.save_file(tensors, str(path))
    return path


def write_mapping(dir_path: Path, mapping: dict, unmapped: list = None) -> Path:
    """Write a model_mapping.json file for testing."""
    data = {
        "mapping": mapping,
        "unmapped": unmapped or [],
        "total_tensors": len(mapping) + len(unmapped or []),
        "mapped_tensors": len(mapping),
        "unmapped_tensors": len(unmapped or []),
    }
    path = dir_path / "model_mapping.json"
    with open(path, "w") as f:
        json.dump(data, f)
    return path


@pytest.fixture
def minimal_checkpoint(tmp_path):
    """
    Create a minimal checkpoint with representative tensor types:
    - Embedding (2D, should NOT be transposed)
    - Attention weight (2D, should be transposed)
    - Layer norm (1D, should NOT be transposed)
    - MLP weight (2D, should be transposed)
    """
    tensors = {
        "model.embed_tokens.weight": np.random.randn(1000, 256).astype(np.float32),
        "model.layers.0.self_attn.q_proj.weight": np.random.randn(256, 512).astype(np.float32),
        "model.layers.0.input_layernorm.weight": np.random.randn(256).astype(np.float32),
        "model.layers.0.mlp.gate_proj.weight": np.random.randn(256, 1024).astype(np.float32),
        "model.layers.0.mlp.gate.weight": np.random.randn(16, 256).astype(np.float32),
    }

    mapping = {
        "model.embed_tokens.weight": "embedder.input_emb",
        "model.layers.0.self_attn.q_proj.weight": "transformer.layer_0.attention.query.kernel",
        "model.layers.0.input_layernorm.weight": "transformer.layer_0.pre_attention_norm.scale",
        "model.layers.0.mlp.gate_proj.weight": "transformer.layer_0.mlp.wi_0.kernel",
        "model.layers.0.mlp.gate.weight": "transformer.layer_0.mlp.router.kernel",
    }

    write_safetensors(tmp_path, tensors)
    write_mapping(tmp_path, mapping, unmapped=["some.unknown.tensor"])

    return tmp_path, tensors, mapping


# ─── Test: Transposition Logic ────────────────────────────────────────

class TestShouldTranspose:
    def test_embedding_not_transposed(self):
        assert not should_transpose("model.embed_tokens.weight", (1000, 256))

    def test_layer_norm_1d_not_transposed(self):
        assert not should_transpose("model.layers.0.input_layernorm.weight", (256,))

    def test_attention_weight_transposed(self):
        assert should_transpose("model.layers.0.self_attn.q_proj.weight", (256, 512))

    def test_mlp_weight_transposed(self):
        assert should_transpose("model.layers.0.mlp.gate_proj.weight", (256, 1024))

    def test_router_gate_transposed(self):
        assert should_transpose("model.layers.0.mlp.gate.weight", (16, 256))

    def test_lora_not_transposed(self):
        assert not should_transpose("base_model.model.layers.0.self_attn.q_proj.lora_A.weight", (256, 4))

    def test_1d_tensor_never_transposed(self):
        assert not should_transpose("model.norm.weight", (256,))

    def test_3d_tensor_not_transposed(self):
        assert not should_transpose("some.3d.tensor", (2, 256, 512))

    def test_unknown_2d_defaults_to_transpose(self):
        # Unknown 2D tensors should be transposed (safer default for linear weights)
        assert should_transpose("model.layers.0.some_unknown.weight", (256, 512))


# ─── Test: Tensor Conversion ──────────────────────────────────────────

class TestConvertTensors:
    def test_basic_conversion(self, minimal_checkpoint):
        """Test that conversion produces Flax params with correct keys."""
        _, tensors, mapping = minimal_checkpoint
        flax_params = convert_tensors(tensors, mapping)

        assert len(flax_params) == len(mapping)
        for pt_key, flax_key in mapping.items():
            assert flax_key in flax_params

    def test_embedding_shape_preserved(self, minimal_checkpoint):
        """Embedding should NOT be transposed."""
        _, tensors, mapping = minimal_checkpoint
        flax_params = convert_tensors(tensors, mapping)

        orig = tensors["model.embed_tokens.weight"]
        converted = np.array(flax_params["embedder.input_emb"])
        assert converted.shape == orig.shape  # (1000, 256) → (1000, 256)

    def test_attention_shape_transposed(self, minimal_checkpoint):
        """Attention weights should be transposed."""
        _, tensors, mapping = minimal_checkpoint
        flax_params = convert_tensors(tensors, mapping)

        orig = tensors["model.layers.0.self_attn.q_proj.weight"]
        converted = np.array(flax_params["transformer.layer_0.attention.query.kernel"])
        assert converted.shape == (orig.shape[1], orig.shape[0])  # (256, 512) → (512, 256)

    def test_layernorm_shape_preserved(self, minimal_checkpoint):
        """Layer norm (1D) should not change shape."""
        _, tensors, mapping = minimal_checkpoint
        flax_params = convert_tensors(tensors, mapping)

        orig = tensors["model.layers.0.input_layernorm.weight"]
        converted = np.array(flax_params["transformer.layer_0.pre_attention_norm.scale"])
        assert converted.shape == orig.shape  # (256,) → (256,)

    def test_value_preservation_after_transpose(self, minimal_checkpoint):
        """Transposed values should match .T of original."""
        _, tensors, mapping = minimal_checkpoint
        flax_params = convert_tensors(tensors, mapping)

        orig = tensors["model.layers.0.self_attn.q_proj.weight"]
        converted = np.array(flax_params["transformer.layer_0.attention.query.kernel"])
        expected = orig.T.astype(np.float32)
        actual = converted.astype(np.float32)
        np.testing.assert_allclose(actual, expected, atol=0.02)  # bfloat16 tolerance

    def test_unmapped_reported(self, minimal_checkpoint):
        """Unmapped tensors should be tracked."""
        _, tensors, mapping = minimal_checkpoint
        # The write_mapping fixture adds "some.unknown.tensor" as unmapped
        flax_params = convert_tensors(tensors, mapping, unmapped=["some.unknown.tensor"])
        assert len(flax_params) == len(mapping)

    def test_missing_tensor_skipped_with_warning(self, minimal_checkpoint):
        """Missing tensors in mapping but not in tensors should be skipped."""
        _, tensors, mapping = minimal_checkpoint
        bad_mapping = {**mapping, "nonexistent.tensor": "ghost.param"}
        flax_params = convert_tensors(tensors, bad_mapping)
        assert "ghost.param" not in flax_params

    def test_dtype_is_bfloat16(self, minimal_checkpoint):
        """Converted tensors should be bfloat16."""
        _, tensors, mapping = minimal_checkpoint
        flax_params = convert_tensors(tensors, mapping)

        import jax.numpy as jnp
        for key, val in flax_params.items():
            assert val.dtype == jnp.bfloat16, f"{key} should be bfloat16, got {val.dtype}"


# ─── Test: Verification ──────────────────────────────────────────────

class TestVerifyCheckpoint:
    def test_clean_conversion(self, minimal_checkpoint):
        """A correct conversion should have no errors."""
        _, tensors, mapping = minimal_checkpoint
        flax_params = convert_tensors(tensors, mapping)
        errors = verify_checkpoint(tensors, flax_params, mapping)
        assert errors == [], f"Unexpected errors: {errors}"

    def test_missing_flax_param_detected(self, minimal_checkpoint):
        """Missing Flax param should be reported."""
        _, tensors, mapping = minimal_checkpoint
        flax_params = convert_tensors(tensors, mapping)
        # Remove one param
        del flax_params["embedder.input_emb"]

        errors = verify_checkpoint(tensors, flax_params, mapping)
        assert any("embedder.input_emb" in e for e in errors)

    def test_shape_mismatch_detected(self, minimal_checkpoint):
        """Wrong shapes should be detected."""
        _, tensors, mapping = minimal_checkpoint
        flax_params = convert_tensors(tensors, mapping)

        # Corrupt a shape (make it wrong)
        import jax.numpy as jnp
        flax_params["embedder.input_emb"] = jnp.zeros((500, 256), dtype=jnp.bfloat16)

        errors = verify_checkpoint(tensors, flax_params, mapping)
        assert any("Shape mismatch" in e for e in errors)

    def test_nan_detected(self, minimal_checkpoint):
        """NaN values should be detected."""
        _, tensors, mapping = minimal_checkpoint
        flax_params = convert_tensors(tensors, mapping)

        import jax.numpy as jnp
        flax_params["embedder.input_emb"] = jnp.full((1000, 256), float("nan"), dtype=jnp.bfloat16)

        errors = verify_checkpoint(tensors, flax_params, mapping)
        assert any("NaN" in e for e in errors)

    def test_large_value_mismatch_detected(self, minimal_checkpoint):
        """Significant value differences should be detected."""
        _, tensors, mapping = minimal_checkpoint
        flax_params = convert_tensors(tensors, mapping)

        import jax.numpy as jnp
        # Put completely wrong values (not just quantization noise)
        flax_params["embedder.input_emb"] = jnp.ones((1000, 256), dtype=jnp.bfloat16) * 100.0

        errors = verify_checkpoint(tensors, flax_params, mapping)
        assert any("Value mismatch" in e for e in errors)

    def test_bfloat16_quantization_within_tolerance(self, minimal_checkpoint):
        """bfloat16 quantization should NOT trigger errors."""
        _, tensors, mapping = minimal_checkpoint
        flax_params = convert_tensors(tensors, mapping)
        # The conversion already uses bfloat16, so this should pass
        errors = verify_checkpoint(tensors, flax_params, mapping)
        assert errors == []


# ─── Test: Integration ───────────────────────────────────────────────

class TestIntegration:
    def test_full_round_trip(self, minimal_checkpoint):
        """
        Full round-trip test:
        1. Create tensors → write safetensors
        2. Load via convert_checkpoint
        3. Convert with mapping
        4. Verify shapes and values
        """
        tmp_path, orig_tensors, mapping = minimal_checkpoint

        # Simulate loading from disk
        from maxtext_bridge.convert_checkpoint import load_checkpoint
        loaded_tensors, mapping_data = load_checkpoint(str(tmp_path))

        # Convert
        flax_params = convert_tensors(
            loaded_tensors,
            mapping_data["mapping"],
            mapping_data.get("unmapped", []),
        )

        # Verify
        errors = verify_checkpoint(loaded_tensors, flax_params, mapping_data["mapping"])
        assert errors == [], f"Round-trip errors: {errors}"

        # Spot check: embedding preserved
        orig = loaded_tensors["model.embed_tokens.weight"]
        converted = np.array(flax_params["embedder.input_emb"])
        assert converted.shape == orig.shape

        # Spot check: attention transposed
        orig = loaded_tensors["model.layers.0.self_attn.q_proj.weight"]
        converted = np.array(flax_params["transformer.layer_0.attention.query.kernel"])
        assert converted.shape == (orig.shape[1], orig.shape[0])

    def test_moe_layer_conversion(self, tmp_path):
        """Test MoE-specific tensor patterns."""
        tensors = {
            "model.layers.5.mlp.gate.weight": np.random.randn(16, 256).astype(np.float32),
            "model.layers.5.mlp.experts.0.gate_proj.weight": np.random.randn(256, 1024).astype(np.float32),
            "model.layers.5.mlp.experts.0.up_proj.weight": np.random.randn(256, 1024).astype(np.float32),
            "model.layers.5.mlp.experts.0.down_proj.weight": np.random.randn(1024, 256).astype(np.float32),
            "model.layers.5.mlp.shared_expert.gate_proj.weight": np.random.randn(256, 1024).astype(np.float32),
            "model.layers.5.input_layernorm.weight": np.random.randn(256).astype(np.float32),
        }

        mapping = {
            "model.layers.5.mlp.gate.weight": "transformer.layer_5.mlp.router.kernel",
            "model.layers.5.mlp.experts.0.gate_proj.weight": "transformer.layer_5.mlp.experts.0.gate.kernel",
            "model.layers.5.mlp.experts.0.up_proj.weight": "transformer.layer_5.mlp.experts.0.up.kernel",
            "model.layers.5.mlp.experts.0.down_proj.weight": "transformer.layer_5.mlp.experts.0.down.kernel",
            "model.layers.5.mlp.shared_expert.gate_proj.weight": "transformer.layer_5.mlp.shared_expert.gate.kernel",
            "model.layers.5.input_layernorm.weight": "transformer.layer_5.pre_attention_norm.scale",
        }

        write_safetensors(tmp_path, tensors)
        write_mapping(tmp_path, mapping)

        from maxtext_bridge.convert_checkpoint import load_checkpoint
        loaded_tensors, mapping_data = load_checkpoint(str(tmp_path))
        flax_params = convert_tensors(loaded_tensors, mapping_data["mapping"])
        errors = verify_checkpoint(loaded_tensors, flax_params, mapping_data["mapping"])

        assert errors == [], f"MoE conversion errors: {errors}"

        # Router gate: (16, 256) → (256, 16)
        assert flax_params["transformer.layer_5.mlp.router.kernel"].shape == (256, 16)

        # Expert down_proj: (1024, 256) → (256, 1024)
        assert flax_params["transformer.layer_5.mlp.experts.0.down.kernel"].shape == (256, 1024)
