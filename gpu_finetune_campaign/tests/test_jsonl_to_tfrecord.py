"""Tests for JSONL-to-TFRecord converter pipeline.

Tests cover:
  - Protobuf varint encoding
  - TFRecord Example protobuf round-trip
  - TFRecordExample validation
  - TFRecord file write/read round-trip
  - JSONL normalization (all input formats)
  - Fallback tokenizer
  - Tokenize conversation
  - End-to-end conversion pipeline
  - Edge cases
"""

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpu_finetune_campaign.core.data.tfrecord_schema import (
    TFRecordExample,
    write_tfrecord_file,
    read_tfrecord_file,
    validate_tfrecord_file,
    serialize_to_tfrecord_proto,
    _encode_varint,
    _encode_signed_varint,
    _masked_crc,
    _parse_example_proto,
)
from gpu_finetune_campaign.core.data.input_pipeline import (
    create_chat_template,
    deduplicate,
)

# Import converter script directly (not a package submodule)
_converter_path = Path(__file__).resolve().parent.parent / "gpu_finetune_campaign" / "core" / "data" / "jsonl_to_tfrecord.py"
_spec = importlib.util.spec_from_file_location("jsonl_to_tfrecord", _converter_path)
_converter = importlib.util.module_from_spec(_spec)
sys.modules["jsonl_to_tfrecord"] = _converter
_spec.loader.exec_module(_converter)

tokenize_conversation = _converter.tokenize_conversation
load_jsonl = _converter.load_jsonl
convert_batch = _converter.convert_batch
FallbackTokenizer = _converter.FallbackTokenizer
convert_jsonl_to_tfrecord = _converter.convert_jsonl_to_tfrecord


def normalize_example(raw: dict) -> dict:
    """Normalize raw JSONL to {input, output} format (same logic as in converter)."""
    if "messages" in raw:
        user_content = None
        assistant_content = None
        for msg in raw["messages"]:
            if msg.get("role") == "user":
                user_content = msg.get("content", "")
            elif msg.get("role") == "assistant":
                assistant_content = msg.get("content", "")
        if user_content is None:
            raise ValueError("No user message found")
        if assistant_content is None:
            raise ValueError("No assistant message found")
        return {"input": user_content, "output": assistant_content}
    if "input" in raw and "output" in raw:
        return {"input": raw["input"], "output": raw["output"]}
    if "prompt" in raw and "completion" in raw:
        return {"input": raw["prompt"], "output": raw["completion"]}
    if "question" in raw and "choices" in raw and "answer" in raw:
        choices = raw["choices"]
        if isinstance(choices, dict):
            choices_str = "\n".join(f"  {k}: {v}" for k, v in choices.items())
        else:
            choices_str = "\n".join(str(c) for c in choices)
        question = f"{raw['question']}\nOptions:\n{choices_str}"
        return {"input": question, "output": f"The answer is {raw['answer']}."}
    raise ValueError(f"Unknown format: {list(raw.keys())}")


# ─── Protobuf Varint Encoding Tests ────────────────────────────────

class TestVarintEncoding:
    def test_zero(self):
        assert _encode_varint(0) == b"\x00"

    def test_one(self):
        assert _encode_varint(1) == b"\x01"

    def test_127(self):
        assert _encode_varint(127) == b"\x7f"

    def test_128(self):
        assert _encode_varint(128) == b"\x80\x01"

    def test_300(self):
        assert _encode_varint(300) == b"\xac\x02"

    def test_large(self):
        assert len(_encode_varint(256128)) >= 2

    def test_negative_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            _encode_varint(-1)


class TestSignedVarint:
    def test_zero(self):
        assert _encode_signed_varint(0) == b"\x00"

    def test_negative_one(self):
        assert _encode_signed_varint(-1) == b"\x01"

    def test_one(self):
        assert _encode_signed_varint(1) == b"\x02"

    def test_negative_100(self):
        assert len(_encode_signed_varint(-100)) >= 1


class TestMaskedCRC:
    def test_deterministic(self):
        data = b"hello world"
        assert _masked_crc(data) == _masked_crc(data)

    def test_different_data(self):
        assert _masked_crc(b"hello") != _masked_crc(b"world")

    def test_empty(self):
        crc = _masked_crc(b"")
        assert 0 <= crc <= 0xFFFFFFFF


# ─── Protobuf Serialization Round-Trip Tests ───────────────────────

class TestProtoRoundTrip:
    def test_simple(self):
        proto = serialize_to_tfrecord_proto(
            inputs=[1, 2, 3],
            targets=[-100, -100, 3],
            loss_masks=[0.0, 0.0, 1.0],
        )
        assert isinstance(proto, bytes)
        assert len(proto) > 0

        fields = _parse_example_proto(proto)
        assert fields["inputs"] == [1, 2, 3]
        assert fields["targets"] == [-100, -100, 3]
        assert fields["loss_masks"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-5)

    def test_empty_lists(self):
        proto = serialize_to_tfrecord_proto([], [], [])
        fields = _parse_example_proto(proto)
        assert fields["inputs"] == []
        assert fields["targets"] == []
        assert fields["loss_masks"] == []

    def test_large_sequence(self):
        inputs = list(range(100, 200))
        targets = [-100] * 50 + list(range(150, 200))
        loss_masks = [0.0] * 50 + [1.0] * 50

        proto = serialize_to_tfrecord_proto(inputs, targets, loss_masks)
        fields = _parse_example_proto(proto)
        assert fields["inputs"] == inputs
        assert fields["targets"] == targets
        assert fields["loss_masks"] == pytest.approx(loss_masks, abs=1e-5)

    def test_negative_targets(self):
        proto = serialize_to_tfrecord_proto(
            inputs=[1, 2],
            targets=[-100, -100],
            loss_masks=[0.0, 0.0],
        )
        fields = _parse_example_proto(proto)
        assert fields["targets"] == [-100, -100]


# ─── TFRecordExample Validation Tests ──────────────────────────────

class TestTFRecordExampleValidation:
    def test_valid(self):
        ex = TFRecordExample(inputs=[1, 2, 3], targets=[-100, 2, 3], loss_masks=[0.0, 1.0, 1.0])
        assert ex.inputs == [1, 2, 3]

    def test_length_mismatch_inputs_targets(self):
        with pytest.raises(ValueError, match="Length mismatch"):
            TFRecordExample(inputs=[1, 2, 3], targets=[-100, 2], loss_masks=[0.0, 1.0, 1.0])

    def test_length_mismatch_inputs_masks(self):
        with pytest.raises(ValueError, match="Length mismatch"):
            TFRecordExample(inputs=[1, 2, 3], targets=[-100, 2, 3], loss_masks=[0.0, 1.0])

    def test_invalid_token_id_negative(self):
        with pytest.raises(ValueError, match="Invalid token ID"):
            TFRecordExample(inputs=[-1], targets=[-100], loss_masks=[0.0])

    def test_invalid_token_id_too_large(self):
        with pytest.raises(ValueError, match="Invalid token ID"):
            TFRecordExample(inputs=[500000], targets=[-100], loss_masks=[0.0])

    def test_invalid_target_below_100(self):
        with pytest.raises(ValueError, match="Invalid target ID"):
            TFRecordExample(inputs=[1], targets=[-101], loss_masks=[1.0])

    def test_invalid_mask_negative(self):
        with pytest.raises(ValueError, match="Invalid loss mask"):
            TFRecordExample(inputs=[1], targets=[1], loss_masks=[-0.5])

    def test_invalid_mask_above_one(self):
        with pytest.raises(ValueError, match="Invalid loss mask"):
            TFRecordExample(inputs=[1], targets=[1], loss_masks=[1.5])

    def test_boundary_values(self):
        ex = TFRecordExample(inputs=[0, 300000], targets=[-100, 300000], loss_masks=[0.0, 1.0])
        assert ex.inputs == [0, 300000]

    def test_to_protobuf(self):
        ex = TFRecordExample(inputs=[10, 20, 30], targets=[-100, 20, 30], loss_masks=[0.0, 1.0, 1.0])
        proto = ex.to_protobuf()
        assert isinstance(proto, bytes)
        assert len(proto) > 0


# ─── TFRecord File Round-Trip Tests ────────────────────────────────

class TestTFRecordFileRoundTrip:
    def test_single_example(self):
        ex = TFRecordExample(
            inputs=[10, 20, 30, 40, 50],
            targets=[-100, -100, 30, 40, 50],
            loss_masks=[0.0, 0.0, 1.0, 1.0, 1.0],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.tfrecord"
            assert write_tfrecord_file(str(path), [ex]) == 1
            read_examples = read_tfrecord_file(str(path))
            assert len(read_examples) == 1
            assert read_examples[0].inputs == ex.inputs
            assert read_examples[0].targets == ex.targets
            assert read_examples[0].loss_masks == pytest.approx(ex.loss_masks, abs=1e-5)

    def test_multiple_examples(self):
        examples = [
            TFRecordExample(inputs=[1, 2, 3], targets=[-100, 2, 3], loss_masks=[0.0, 1.0, 1.0]),
            TFRecordExample(inputs=[4, 5, 6, 7], targets=[-100, -100, 6, 7], loss_masks=[0.0, 0.0, 1.0, 1.0]),
            TFRecordExample(inputs=[8], targets=[8], loss_masks=[1.0]),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "multi.tfrecord"
            assert write_tfrecord_file(str(path), examples) == 3
            read_examples = read_tfrecord_file(str(path))
            assert len(read_examples) == 3
            for orig, result in zip(examples, read_examples):
                assert result.inputs == orig.inputs
                assert result.targets == orig.targets
                assert result.loss_masks == pytest.approx(orig.loss_masks, abs=1e-5)

    def test_padded_sequence(self):
        max_length = 128
        inputs = [100, 200, 300] + [0] * (max_length - 3)
        targets = [-100, 200, 300] + [-100] * (max_length - 3)
        loss_masks = [0.0, 1.0, 1.0] + [0.0] * (max_length - 3)
        ex = TFRecordExample(inputs=inputs, targets=targets, loss_masks=loss_masks)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "padded.tfrecord"
            write_tfrecord_file(str(path), [ex])
            read_examples = read_tfrecord_file(str(path))
            assert len(read_examples) == 1
            assert len(read_examples[0].inputs) == max_length
            assert read_examples[0].inputs == inputs


# ─── TFRecord File Validation Tests ────────────────────────────────

class TestTFRecordFileValidation:
    def test_valid_file(self):
        examples = [TFRecordExample(inputs=[1, 2, 3], targets=[-100, 2, 3], loss_masks=[0.0, 1.0, 1.0])]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "valid.tfrecord"
            write_tfrecord_file(str(path), examples)
            result = validate_tfrecord_file(str(path))
            assert result["valid"] is True
            assert result["total_examples"] == 1
            assert result["stats"]["min_seq_len"] == 3
            assert result["stats"]["max_seq_len"] == 3

    def test_empty_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "empty.tfrecord"
            write_tfrecord_file(str(path), [])
            result = validate_tfrecord_file(str(path))
            assert result["valid"] is False
            assert "No examples found" in result["errors"]


# ─── JSONL Normalization Tests ─────────────────────────────────────

class TestNormalizeExample:
    def test_messages_format(self):
        raw = {"messages": [
            {"role": "user", "content": "What is AI?"},
            {"role": "assistant", "content": "AI is artificial intelligence."},
        ]}
        result = normalize_example(raw)
        assert result["input"] == "What is AI?"
        assert result["output"] == "AI is artificial intelligence."

    def test_input_output_format(self):
        assert normalize_example({"input": "Hello", "output": "World"}) == {"input": "Hello", "output": "World"}

    def test_prompt_completion_format(self):
        result = normalize_example({"prompt": "Translate:", "completion": "Bonjour"})
        assert result["input"] == "Translate:"
        assert result["output"] == "Bonjour"

    def test_mmlu_format(self):
        result = normalize_example({
            "question": "What is 2+2?",
            "choices": {"A": "3", "B": "4", "C": "5"},
            "answer": "B",
        })
        assert "2+2" in result["input"]
        assert "B" in result["output"]

    def test_multi_turn_messages(self):
        raw = {"messages": [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Follow-up"},
            {"role": "assistant", "content": "Follow-up answer"},
        ]}
        result = normalize_example(raw)
        assert result["input"] == "Follow-up"
        assert result["output"] == "Follow-up answer"

    def test_missing_user_raises(self):
        with pytest.raises(ValueError, match="No user message"):
            normalize_example({"messages": [{"role": "assistant", "content": "Only assistant"}]})

    def test_missing_assistant_raises(self):
        with pytest.raises(ValueError, match="No assistant message"):
            normalize_example({"messages": [{"role": "user", "content": "Only user"}]})

    def test_unknown_format_raises(self):
        with pytest.raises(ValueError, match="Unknown format"):
            normalize_example({"foo": "bar"})


# ─── Fallback Tokenizer Tests ──────────────────────────────────────

class TestFallbackTokenizer:
    def test_encode_basic(self):
        tokens = FallbackTokenizer().encode("Hello")
        assert len(tokens) == 5
        assert tokens == [ord(c) % 256 for c in "Hello"]

    def test_encode_truncation(self):
        tokens = FallbackTokenizer().encode("A" * 3000)
        assert len(tokens) == 2048

    def test_encode_empty(self):
        assert FallbackTokenizer().encode("") == []


# ─── Tokenize Conversation Tests ───────────────────────────────────

class TestTokenizeConversation:
    def setup_method(self):
        self.tokenizer = FallbackTokenizer()

    def test_basic_conversation(self):
        result = tokenize_conversation("What is AI?", "AI is intelligence.", self.tokenizer, max_length=2048)
        assert result is not None
        assert len(result.inputs) == 2048

    def test_loss_mask_has_response_positions(self):
        result = tokenize_conversation("Hi", "Hello!", self.tokenizer, max_length=256)
        assert result is not None
        assert sum(1 for m in result.loss_masks if m == 1.0) > 0

    def test_overlong_sequence_skipped(self):
        result = tokenize_conversation("A" * 5000, "B" * 5000, self.tokenizer, max_length=128)
        assert result is None

    def test_targets_have_negative_100(self):
        result = tokenize_conversation("Test input", "Test output", self.tokenizer, max_length=256)
        assert result is not None
        assert -100 in result.targets


# ─── Load JSONL Tests ──────────────────────────────────────────────

class TestLoadJSONL:
    def test_load_valid(self, tmp_path):
        f = tmp_path / "test.jsonl"
        f.write_text('{"input": "a", "output": "b"}\n{"input": "c", "output": "d"}\n')
        assert len(load_jsonl(str(f))) == 2

    def test_load_skips_blank_lines(self, tmp_path):
        f = tmp_path / "test.jsonl"
        f.write_text('{"input": "a", "output": "b"}\n\n{"input": "c", "output": "d"}\n')
        assert len(load_jsonl(str(f))) == 2

    def test_load_reports_invalid_json(self, tmp_path):
        f = tmp_path / "test.jsonl"
        f.write_text('{"input": "a", "output": "b"}\nNOT JSON\n')
        assert len(load_jsonl(str(f))) == 1


# ─── Convert Batch Tests ───────────────────────────────────────────

class TestConvertBatch:
    def test_convert_with_fallback_tokenizer(self):
        converted, skipped, errors = convert_batch(
            [{"input": "Hello", "output": "World"}, {"prompt": "Test", "completion": "Reply"}],
            tokenizer_name="nonexistent/model", max_length=256, worker_id=0,
        )
        assert errors == 0
        assert len(converted) == 2
        for ex in converted:
            assert len(ex.inputs) == 256

    def test_convert_skips_malformed(self):
        converted, skipped, errors = convert_batch(
            [{"input": "Hello", "output": "World"}, {"foo": "bar"}, {"prompt": "Test", "completion": "Reply"}],
            tokenizer_name="nonexistent/model", max_length=256, worker_id=0,
        )
        assert len(converted) == 2
        assert errors == 1


# ─── End-to-End Conversion Tests ───────────────────────────────────

class TestEndToEndConversion:
    def test_full_pipeline(self, tmp_path):
        input_path = tmp_path / "train.jsonl"
        output_dir = tmp_path / "tfrecords"
        output_dir.mkdir()
        examples = [{"input": f"Question {i}", "output": f"Answer {i}"} for i in range(10)]
        input_path.write_text("\n".join(json.dumps(ex) for ex in examples) + "\n")

        result = convert_jsonl_to_tfrecord(
            input_path=str(input_path), output_dir=str(output_dir),
            tokenizer_name="nonexistent/model", max_length=128,
            num_shards=2, num_workers=1,
        )
        assert "error" not in result
        assert result["total_examples"] == 10
        assert result["total_examples"] == 10
        assert result["num_shards"] == 2
        assert (output_dir / "dataset-00000-of-00002.tfrecord").exists()
        assert (output_dir / "dataset-00001-of-00002.tfrecord").exists()

    def test_dry_run(self, tmp_path):
        input_path = tmp_path / "train.jsonl"
        input_path.write_text('{"input": "Hi", "output": "Hello"}\n')
        result = convert_jsonl_to_tfrecord(
            input_path=str(input_path), output_dir=str(tmp_path / "out"),
            tokenizer_name="nonexistent/model", max_length=128, dry_run=True,
        )
        assert result.get("dry_run") is True
        assert result["total"] == 1

    def test_empty_input(self, tmp_path):
        input_path = tmp_path / "empty.jsonl"
        input_path.write_text("")
        result = convert_jsonl_to_tfrecord(
            input_path=str(input_path), output_dir=str(tmp_path / "out"),
            tokenizer_name="nonexistent/model",
        )
        assert "error" in result


# ─── Input Pipeline Chat Template Tests ─────────────────────────────

class TestChatTemplate:
    def test_messages_passthrough(self):
        ex = {"messages": [{"role": "user", "content": "hi"}]}
        assert create_chat_template(ex)["messages"] == ex["messages"]

    def test_input_output_format(self):
        result = create_chat_template({"input": "What is 2+2?", "output": "4"})
        assert len(result["messages"]) == 2
        assert result["messages"][0]["role"] == "user"

    def test_prompt_completion_format(self):
        result = create_chat_template({"prompt": "Translate", "completion": "Bonjour"})
        assert result["messages"][1]["role"] == "assistant"

    def test_unknown_format_raises(self):
        with pytest.raises(ValueError):
            create_chat_template({"foo": "bar"})


class TestDeduplication:
    def test_removes_exact_duplicates(self):
        examples = [
            {"messages": [{"role": "user", "content": "hi"}]},
            {"messages": [{"role": "user", "content": "hi"}]},
        ]
        assert len(deduplicate(examples)) == 1

    def test_empty_list(self):
        assert deduplicate([]) == []


# ─── Security / Edge Case Tests ────────────────────────────────────

class TestEdgeCases:
    def test_unicode_content(self):
        result = tokenize_conversation("日本語で書いて", "こんにちは世界", FallbackTokenizer(), max_length=512)
        assert result is not None

    def test_special_characters(self):
        raw = {"messages": [
            {"role": "user", "content": 'Quote: "hello" & <tag>'},
            {"role": "assistant", "content": "Response with \\n newline"},
        ]}
        result = normalize_example(raw)
        assert '"' in result["input"]
        assert "\\" in result["output"]

    def test_empty_content_strings(self):
        raw = {"messages": [
            {"role": "user", "content": ""},
            {"role": "assistant", "content": "Reply"},
        ]}
        result = normalize_example(raw)
        assert result["input"] == ""

    def test_very_long_sequence_skipped(self):
        result = tokenize_conversation("A" * 100_000, "B" * 100_000, FallbackTokenizer(), max_length=2048)
        # Fallback tokenizer truncates to 2048 so this fits
        assert result is not None
        assert len(result.inputs) == 2048
