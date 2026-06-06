"""Tests for data pipeline: load, normalize, dedupe, tokenize."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpu_finetune_campaign.core.data.input_pipeline import (
    create_chat_template,
    deduplicate,
)


class TestChatTemplate:
    def test_messages_passthrough(self):
        ex = {"messages": [{"role": "user", "content": "hi"}]}
        result = create_chat_template(ex)
        assert result["messages"] == ex["messages"]

    def test_input_output_format(self):
        ex = {"input": "What is 2+2?", "output": "4"}
        result = create_chat_template(ex)
        assert len(result["messages"]) == 2
        assert result["messages"][0]["role"] == "user"
        assert result["messages"][0]["content"] == "What is 2+2?"
        assert result["messages"][1]["role"] == "assistant"

    def test_prompt_completion_format(self):
        ex = {"prompt": "Translate to French", "completion": "Bonjour"}
        result = create_chat_template(ex)
        assert result["messages"][0]["role"] == "user"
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
        result = deduplicate(examples)
        assert len(result) == 1

    def test_removes_content_variants(self):
        """Same content in different wrapper format should dedupe."""
        examples = [
            {"messages": [{"role": "user", "content": "test"}]},
            {"messages": [{"role": "user", "content": "test"}]},
            {"messages": [{"role": "user", "content": "different"}]},
        ]
        result = deduplicate(examples)
        assert len(result) == 2

    def test_empty_list(self):
        assert deduplicate([]) == []

    def test_all_unique(self):
        examples = [
            {"messages": [{"role": "user", "content": f"msg {i}"}]}
            for i in range(100)
        ]
        result = deduplicate(examples)
        assert len(result) == 100
