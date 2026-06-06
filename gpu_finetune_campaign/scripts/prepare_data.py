#!/usr/bin/env python3
"""Data preparation: merge, dedupe, tokenize JSONL sources."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpu_finetune_campaign.core.data.input_pipeline import (
    load_jsonl_datasets,
    deduplicate,
    create_chat_template,
)


def main():
    parser = argparse.ArgumentParser(description="Prepare training data")
    parser.add_argument("--sources", nargs="+", required=True, help="JSONL source files")
    parser.add_argument("--base-dir", default=".", help="Base directory for sources")
    parser.add_argument("--output", default="data/prepared.jsonl", help="Output JSONL path")
    args = parser.parse_args()

    # Load
    examples = load_jsonl_datasets(args.sources, args.base_dir)

    # Normalize to chat template
    chat_examples = []
    for ex in examples:
        try:
            chat_examples.append(create_chat_template(ex))
        except ValueError as e:
            print(f"[WARN] Skipping malformed example: {e}")

    # Deduplicate
    unique = deduplicate(chat_examples)

    # Write output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        for ex in unique:
            f.write(json.dumps(ex) + "\n")

    print(f"[PREPARE] Written {len(unique)} examples to {output_path}")


if __name__ == "__main__":
    main()
