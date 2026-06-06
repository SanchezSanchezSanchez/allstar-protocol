#!/usr/bin/env python3
"""Generate eval test data for the Gemma 4 eval harness.

Creates structured JSONL files for:
  1. Instruction-tuning eval (messages, input/output, prompt/completion formats)
  2. MMLU-style multiple choice benchmark
  3. Synthetic stress test (large file for throughput measurement)

Usage:
  python scripts/generate_eval_data.py --output data/eval/
  python scripts/generate_eval_data.py --output data/eval/ --mmlu-samples 200
  python scripts/generate_eval_data.py --output data/eval/ --it-samples 50
"""

import argparse
import json
import random
from pathlib import Path

# Seed for reproducibility
random.seed(42)


# ─── Instruction-Tuning Templates ──────────────────────────────────

IT_TEMPLATES = [
    {
        "question": "What is the difference between supervised and unsupervised learning?",
        "answer": "Supervised learning uses labeled data with known outputs to train models, while unsupervised learning finds patterns in unlabeled data without predefined outputs. Supervised learning is used for classification and regression tasks, whereas unsupervised learning is used for clustering and dimensionality reduction.",
        "category": "machine_learning",
    },
    {
        "question": "Explain how a transformer architecture works in simple terms.",
        "answer": "A transformer is a neural network that processes sequences of data using self-attention. It looks at all words in a sentence simultaneously and weighs their importance relative to each other. This allows it to understand context better than older models that processed words one at a time. Transformers have an encoder that understands input and a decoder that generates output.",
        "category": "deep_learning",
    },
    {
        "question": "What is the time complexity of quicksort in the average and worst case?",
        "answer": "Quicksort has an average time complexity of O(n log n), which makes it efficient for most inputs. In the worst case, when the pivot is always the smallest or largest element, it degrades to O(n squared). However, with good pivot selection strategies like random pivoting or median-of-three, the worst case is rare in practice.",
        "category": "algorithms",
    },
    {
        "question": "What is the purpose of a learning rate scheduler in neural network training?",
        "answer": "A learning rate scheduler adjusts the learning rate during training to improve convergence. It typically starts with a higher learning rate for fast initial progress, then gradually reduces it to fine-tune the model. Common strategies include step decay, cosine annealing, and warm-up followed by decay. This prevents overshooting the optimum and helps the model settle into a good minimum.",
        "category": "deep_learning",
    },
    {
        "question": "What is the bias-variance tradeoff?",
        "answer": "The bias-variance tradeoff describes the tension between a model's ability to fit training data (low bias) and its ability to generalize to new data (low variance). High bias leads to underfitting where the model is too simple. High variance leads to overfitting where the model memorizes training data. The goal is to find a balance that minimizes total error.",
        "category": "machine_learning",
    },
    {
        "question": "How does batch normalization work and why is it useful?",
        "answer": "Batch normalization normalizes the inputs to each layer by adjusting and scaling the activations using the mean and variance of the current mini-batch. This reduces internal covariate shift, allows higher learning rates, acts as a regularizer, and speeds up training. It adds two learnable parameters per feature to restore representational capacity.",
        "category": "deep_learning",
    },
    {
        "question": "What is gradient descent and how does it work?",
        "answer": "Gradient descent is an optimization algorithm that minimizes a function by iteratively moving in the direction of steepest decrease. It computes the gradient (partial derivatives) of the loss function with respect to each parameter, then updates parameters by subtracting a fraction of the gradient. The learning rate controls the step size. Variants include stochastic gradient descent, Adam, and RMSprop.",
        "category": "machine_learning",
    },
    {
        "question": "What is cross-validation and when should you use it?",
        "answer": "Cross-validation is a technique for evaluating model performance by splitting data into multiple train-test folds. In k-fold cross-validation, data is divided into k subsets, and the model is trained k times, each time using a different subset as the test set. It provides a more reliable estimate of generalization performance than a single train-test split, especially for small datasets.",
        "category": "machine_learning",
    },
    {
        "question": "Explain the concept of attention in neural networks.",
        "answer": "Attention is a mechanism that allows a model to focus on relevant parts of its input when processing information. Instead of treating all input elements equally, attention computes weighted scores that indicate how much each element should contribute to the current computation. This enables the model to capture long-range dependencies and handle variable-length inputs effectively.",
        "category": "deep_learning",
    },
    {
        "question": "What is overfitting and how can you prevent it?",
        "answer": "Overfitting occurs when a model learns the training data too well, including noise and random fluctuations, resulting in poor performance on new data. Prevention techniques include: regularization (L1, L2), dropout, early stopping, data augmentation, reducing model complexity, and using more training data. Cross-validation helps detect overfitting during development.",
        "category": "machine_learning",
    },
]

MC_CATEGORIES = {
    "mathematics": [
        {
            "question": "What is the derivative of sin(x)?",
            "choices": {"A": "cos(x)", "B": "-cos(x)", "C": "tan(x)", "D": "-sin(x)"},
            "answer": "A",
        },
        {
            "question": "What is the integral of 1/x dx?",
            "choices": {"A": "x", "B": "ln|x| + C", "C": "e^x + C", "D": "1/x^2 + C"},
            "answer": "B",
        },
        {
            "question": "What is the value of e^(i*pi)?",
            "choices": {"A": "0", "B": "1", "C": "-1", "D": "i"},
            "answer": "C",
        },
        {
            "question": "What is the determinant of a 2x2 identity matrix?",
            "choices": {"A": "0", "B": "1", "C": "2", "D": "-1"},
            "answer": "B",
        },
        {
            "question": "What is the sum of angles in a triangle in degrees?",
            "choices": {"A": "90", "B": "180", "C": "270", "D": "360"},
            "answer": "B",
        },
    ],
    "physics": [
        {
            "question": "What is Newton's second law of motion?",
            "choices": {"A": "F = ma", "B": "E = mc^2", "C": "V = IR", "D": "P = IV"},
            "answer": "A",
        },
        {
            "question": "What is the unit of electrical resistance?",
            "choices": {"A": "Ampere", "B": "Volt", "C": "Ohm", "D": "Watt"},
            "answer": "C",
        },
        {
            "question": "What is the speed of light in vacuum (approx)?",
            "choices": {"A": "3 x 10^6 m/s", "B": "3 x 10^8 m/s", "C": "3 x 10^10 m/s", "D": "3 x 10^12 m/s"},
            "answer": "B",
        },
        {
            "question": "What particle mediates the electromagnetic force?",
            "choices": {"A": "Gluon", "B": "Photon", "C": "W boson", "D": "Graviton"},
            "answer": "B",
        },
    ],
    "computer_science": [
        {
            "question": "What is the worst-case time complexity of binary search?",
            "choices": {"A": "O(n)", "B": "O(log n)", "C": "O(n log n)", "D": "O(1)"},
            "answer": "B",
        },
        {
            "question": "Which data structure uses FIFO ordering?",
            "choices": {"A": "Stack", "B": "Queue", "C": "Heap", "D": "Tree"},
            "answer": "B",
        },
        {
            "question": "What does NP stand for in computational complexity?",
            "choices": {"A": "Non-Polynomial", "B": "Nondeterministic Polynomial", "C": "Not Practical", "D": "New Processing"},
            "answer": "B",
        },
        {
            "question": "What is the default port for HTTPS?",
            "choices": {"A": "80", "B": "443", "C": "8080", "D": "22"},
            "answer": "B",
        },
    ],
    "chemistry": [
        {
            "question": "What is the chemical symbol for gold?",
            "choices": {"A": "Go", "B": "Gd", "C": "Au", "D": "Ag"},
            "answer": "C",
        },
        {
            "question": "What is the atomic number of carbon?",
            "choices": {"A": "4", "B": "6", "C": "8", "D": "12"},
            "answer": "B",
        },
        {
            "question": "What type of bond involves sharing of electron pairs?",
            "choices": {"A": "Ionic", "B": "Covalent", "C": "Metallic", "D": "Hydrogen"},
            "answer": "B",
        },
    ],
    "biology": [
        {
            "question": "What is the powerhouse of the cell?",
            "choices": {"A": "Nucleus", "B": "Ribosome", "C": "Mitochondria", "D": "Golgi apparatus"},
            "answer": "C",
        },
        {
            "question": "What molecule carries genetic information?",
            "choices": {"A": "RNA", "B": "DNA", "C": "Protein", "D": "Lipid"},
            "answer": "B",
        },
        {
            "question": "How many chromosomes do humans have?",
            "choices": {"A": "23", "B": "44", "C": "46", "D": "48"},
            "answer": "C",
        },
    ],
}


def generate_instruction_tuning(n_samples: int) -> list:
    """Generate instruction-tuning eval data in multiple formats."""
    examples = []

    # Repeat templates with variations to reach n_samples
    while len(examples) < n_samples:
        template = IT_TEMPLATES[len(examples) % len(IT_TEMPLATES)]
        fmt = len(examples) % 3

        if fmt == 0:
            # messages format (chat template)
            examples.append({
                "messages": [
                    {"role": "user", "content": template["question"]},
                    {"role": "assistant", "content": template["answer"]},
                ],
                "category": template["category"],
            })
        elif fmt == 1:
            # input/output format
            examples.append({
                "input": template["question"],
                "output": template["answer"],
                "category": template["category"],
            })
        else:
            # prompt/completion format
            examples.append({
                "prompt": template["question"],
                "completion": template["answer"],
                "category": template["category"],
            })

    return examples[:n_samples]


def generate_multiple_choice(n_samples: int = 100) -> list:
    """Generate MMLU-style multiple choice eval data."""
    examples = []

    for category, questions in MC_CATEGORIES.items():
        for q in questions:
            examples.append({
                "question": q["question"],
                "choices": q["choices"],
                "answer": q["answer"],
                "category": category,
            })

    # Pad to n_samples by cycling categories
    while len(examples) < n_samples:
        for category, questions in MC_CATEGORIES.items():
            if len(examples) >= n_samples:
                break
            q = questions[len(examples) % len(questions)]
            examples.append({
                "question": q["question"],
                "choices": q["choices"],
                "answer": q["answer"],
                "category": category,
            })

    random.shuffle(examples)
    return examples[:n_samples]


def write_jsonl(data: list, path: Path):
    """Write data to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[DATA] Written {len(data)} examples to {path}")


def main():
    parser = argparse.ArgumentParser(description="Generate eval test data")
    parser.add_argument("--output", default="data/eval", help="Output directory")
    parser.add_argument("--it-samples", type=int, default=100, help="Instruction tuning samples")
    parser.add_argument("--mmlu-samples", type=int, default=100, help="MMLU-style samples")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Instruction-tuning eval data
    it_data = generate_instruction_tuning(args.it_samples)
    write_jsonl(it_data, output_dir / "it_eval.jsonl")

    # MMLU-style multiple choice
    mc_data = generate_multiple_choice(args.mmlu_samples)
    write_jsonl(mc_data, output_dir / "mmlu_eval.jsonl")

    # Small test file (for quick validation)
    it_small = it_data[:10]
    write_jsonl(it_small, output_dir / "test_quick.jsonl")

    mc_small = mc_data[:20]
    write_jsonl(mc_small, output_dir / "mmlu_quick.jsonl")

    print(f"\n[EVAL DATA] Generated {args.it_samples} IT + {args.mmlu_samples} MC samples")
    print(f"[EVAL DATA] Files: {output_dir}/it_eval.jsonl, {output_dir}/mmlu_eval.jsonl")
    print(f"[EVAL DATA] Quick: {output_dir}/test_quick.jsonl, {output_dir}/mmlu_quick.jsonl")


if __name__ == "__main__":
    main()
