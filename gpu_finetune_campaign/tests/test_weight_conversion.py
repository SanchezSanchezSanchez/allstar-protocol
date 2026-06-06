"""Tests for PyTorch → JAX/Flax weight conversion module."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpu_finetune_campaign.models.weight_conversion import (
    map_tensor_name,
    export_for_conversion,
    PYTORCH_TO_FLAX_MAP,
    MOE_TENSOR_PATTERNS,
)


class TestTensorNameMapping:
    """Verify PyTorch → Flax name mapping correctness."""

    def test_direct_mapping_embed(self):
        result = map_tensor_name("model.embed_tokens.weight")
        assert result == "embedder.input_emb"

    def test_direct_mapping_final_norm(self):
        result = map_tensor_name("model.norm.weight")
        assert result == "final_norm.scale"

    def test_direct_mapping_lm_head(self):
        result = map_tensor_name("lm_head.weight")
        assert result == "lm_head.kernel"

    def test_layer_attention(self):
        result = map_tensor_name("model.layers.0.self_attn.q_proj.weight")
        assert result is not None
        assert "transformer.layer_0" in result
        assert "attention.query" in result

    def test_layer_moe_router(self):
        result = map_tensor_name("model.layers.5.mlp.gate.weight")
        assert result is not None
        assert "transformer.layer_5" in result
        assert "router" in result

    def test_layer_moe_expert(self):
        result = map_tensor_name("model.layers.3.mlp.experts.42.gate_proj.weight")
        assert result is not None
        assert "transformer.layer_3" in result
        assert "experts" in result

    def test_lora_passthrough(self):
        """LoRA tensors keep their original names."""
        result = map_tensor_name("base_model.model.layers.0.self_attn.q_proj.lora_A.weight")
        assert result == "base_model.model.layers.0.self_attn.q_proj.lora_A.weight"

    def test_unmapped_returns_none(self):
        result = map_tensor_name("some.unknown.tensor")
        assert result is None

    def test_multiple_layers(self):
        """Test various layer indices map correctly."""
        for i in [0, 15, 29]:  # first, middle, last
            result = map_tensor_name(f"model.layers.{i}.input_layernorm.weight")
            assert result is not None
            assert f"layer_{i}" in result


class TestExportForConversion:
    """Export pipeline tests."""

    @pytest.fixture
    def dummy_model(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(100, 32)
                self.norm = torch.nn.LayerNorm(32)
                self.lm_head = torch.nn.Linear(32, 100)

            def forward(self, x):
                h = self.embed(x)
                h = self.norm(h)
                return self.lm_head(h)

        return TinyModel()

    def test_export_creates_files(self, tmp_path, dummy_model):
        output_path = str(tmp_path / "weights.safetensors")
        mapping = export_for_conversion(dummy_model, output_path)

        assert Path(output_path).exists()
        mapping_path = output_path.replace(".safetensors", "_mapping.json")
        assert Path(mapping_path).exists()

    def test_mapping_file_structure(self, tmp_path, dummy_model):
        output_path = str(tmp_path / "weights.safetensors")
        export_for_conversion(dummy_model, output_path)

        mapping_path = output_path.replace(".safetensors", "_mapping.json")
        with open(mapping_path) as f:
            data = json.load(f)

        assert "mapping" in data
        assert "unmapped" in data
        assert "total_tensors" in data
        assert "mapped_tensors" in data
        assert "unmapped_tensors" in data

    def test_export_fp32_conversion(self, tmp_path, dummy_model):
        """Exported weights should be float32."""
        output_path = str(tmp_path / "weights.safetensors")
        export_for_conversion(dummy_model, output_path)

        from safetensors import safe_open
        with safe_open(output_path, framework="np") as f:
            for key in f.keys():
                arr = f.get_tensor(key)
                assert arr.dtype == "float32", f"Tensor {key} should be float32, got {arr.dtype}"

    def test_export_without_lora(self, tmp_path):
        """When include_lora=False, LoRA tensors excluded."""
        class ModelWithLoRA(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(10, 10)
                self.lora_a = torch.nn.Parameter(torch.randn(10, 4))
                self.lora_b = torch.nn.Parameter(torch.randn(10, 4))

        model = ModelWithLoRA()
        output_path = str(tmp_path / "no_lora.safetensors")
        export_for_conversion(model, output_path, include_lora=False)

        from safetensors import safe_open
        with safe_open(output_path, framework="np") as f:
            keys = list(f.keys())
            for key in keys:
                assert "lora" not in key, f"LoRA tensor should be excluded: {key}"

    def test_total_count_matches_state_dict(self, tmp_path, dummy_model):
        output_path = str(tmp_path / "weights.safetensors")
        export_for_conversion(dummy_model, output_path)

        mapping_path = output_path.replace(".safetensors", "_mapping.json")
        with open(mapping_path) as f:
            data = json.load(f)

        expected = len(dummy_model.state_dict())
        assert data["total_tensors"] == expected
        assert data["mapped_tensors"] + data["unmapped_tensors"] == expected
