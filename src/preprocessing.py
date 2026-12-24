"""GPT-2 dialogue tokenization and preprocessing."""

import torch

from datasets import Dataset, DatasetDict, load_from_disk
from transformers import AutoTokenizer

from src.config import (
    MODEL_NAME,
    MAX_LENGTH,
    PROCESSED_DIR,
    RESULTS_DIR,
)

from src.data_loader import load_splits
from src.utils import save_json


# ============================================================
# PREPROCESSING PATHS
# ============================================================

TOKENIZER_DIR = PROCESSED_DIR / "tokenizer"
TOKENIZED_DIR = PROCESSED_DIR / "tokenized"

IGNORE_INDEX = -100


# ============================================================
# TOKENIZER
# ============================================================

def load_tokenizer():
    """Load and configure the GPT-2 tokenizer."""

    source = (
        str(TOKENIZER_DIR)
        if TOKENIZER_DIR.exists()
        else MODEL_NAME
    )

    tokenizer = AutoTokenizer.from_pretrained(
        source,
        use_fast=True
    )

    tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    return tokenizer


# ============================================================
# PROMPT FORMATTING
# ============================================================

def format_prompt(question):
    """Create a dialogue prompt."""

    return f"Question: {question.strip()}\nAnswer:"


def encode_prompt(
    question,
    tokenizer,
    max_prompt_length=MAX_LENGTH
):
    """Encode a prompt while preserving its role markers."""

    prefix_ids = tokenizer.encode(
        "Question:",
        add_special_tokens=False
    )

    question_ids = tokenizer.encode(
        " " + question.strip(),
        add_special_tokens=False
    )

    suffix_ids = tokenizer.encode(
        "\nAnswer:",
        add_special_tokens=False
    )

    available = (
        max_prompt_length
        - len(prefix_ids)
        - len(suffix_ids)
    )

    if available < 1:
        raise ValueError("Prompt length is too small.")

    question_ids = question_ids[:available]

    return prefix_ids + question_ids + suffix_ids


# ============================================================
# DIALOGUE ENCODING
# ============================================================

def assemble_pair(
    question_ids,
    answer_ids,
    prefix_ids,
    suffix_ids,
    eos_token_id,
    max_length=MAX_LENGTH
):
    """Build input IDs, attention mask and answer labels."""

    max_answer_tokens = max_length // 2

    if not answer_ids:
        raise ValueError("Answer contains no tokens.")

    answer_truncated = (
        len(answer_ids) > max_answer_tokens
    )

    answer_ids = answer_ids[:max_answer_tokens]

    question_budget = (
        max_length
        - len(prefix_ids)
        - len(suffix_ids)
        - len(answer_ids)
        - 1
    )

    if question_budget < 1:
        raise ValueError("Sequence length is too small.")

    question_truncated = (
        len(question_ids) > question_budget
    )

    question_ids = question_ids[:question_budget]

    prompt_ids = (
        prefix_ids
        + question_ids
        + suffix_ids
    )

    target_ids = list(answer_ids)

    # EOS is added only when the original answer
    # has not been artificially truncated.

    if not answer_truncated:
        target_ids.append(eos_token_id)

    input_ids = prompt_ids + target_ids

    attention_mask = [1] * len(input_ids)

    labels = (
        [IGNORE_INDEX] * len(prompt_ids)
        + target_ids
    )

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "question_truncated": question_truncated,
        "answer_truncated": answer_truncated,
    }


def encode_pair(
    question,
    answer,
    tokenizer,
    max_length=MAX_LENGTH
):
    """Encode one dialogue pair."""

    prefix_ids = tokenizer.encode(
        "Question:",
        add_special_tokens=False
    )

    suffix_ids = tokenizer.encode(
        "\nAnswer:",
        add_special_tokens=False
    )

    question_ids = tokenizer.encode(
        " " + question.strip(),
        add_special_tokens=False
    )

    answer_ids = tokenizer.encode(
        " " + answer.strip(),
        add_special_tokens=False
    )

    return assemble_pair(
        question_ids,
        answer_ids,
        prefix_ids,
        suffix_ids,
        tokenizer.eos_token_id,
        max_length
    )


# ============================================================
# BATCH TOKENIZATION
# ============================================================

def tokenize_batch(examples, tokenizer):
    """Tokenize multiple dialogue pairs."""

    prefix_ids = tokenizer.encode(
        "Question:",
        add_special_tokens=False
    )

    suffix_ids = tokenizer.encode(
        "\nAnswer:",
        add_special_tokens=False
    )

    questions = [
        " " + text.strip()
        for text in examples["input"]
    ]

    answers = [
        " " + text.strip()
        for text in examples["target"]
    ]

    question_tokens = tokenizer(
        questions,
        add_special_tokens=False,
        return_attention_mask=False,
        truncation=False
    )["input_ids"]

    answer_tokens = tokenizer(
        answers,
        add_special_tokens=False,
        return_attention_mask=False,
        truncation=False
    )["input_ids"]

    output = {
        "input_ids": [],
        "attention_mask": [],
        "labels": [],
        "question_truncated": [],
        "answer_truncated": [],
    }

    for question_ids, answer_ids in zip(
        question_tokens,
        answer_tokens
    ):

        item = assemble_pair(
            question_ids,
            answer_ids,
            prefix_ids,
            suffix_ids,
            tokenizer.eos_token_id
        )

        for key in output:
            output[key].append(item[key])

    return output


# ============================================================
# DYNAMIC PADDING
# ============================================================

class DialogueCollator:
    """Pad sequences dynamically within each batch."""

    def __init__(
        self,
        pad_token_id,
        pad_to_multiple_of=8
    ):

        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):

        max_length = max(
            len(item["input_ids"])
            for item in features
        )

        if self.pad_to_multiple_of:

            multiple = self.pad_to_multiple_of

            max_length = (
                (max_length + multiple - 1)
                // multiple
                * multiple
            )

        input_ids = []
        attention_masks = []
        labels = []

        for item in features:

            length = len(item["input_ids"])
            padding = max_length - length

            input_ids.append(
                list(item["input_ids"])
                + [self.pad_token_id] * padding
            )

            attention_masks.append(
                list(item["attention_mask"])
                + [0] * padding
            )

            labels.append(
                list(item["labels"])
                + [IGNORE_INDEX] * padding
            )

        return {
            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                attention_masks,
                dtype=torch.long
            ),
            "labels": torch.tensor(
                labels,
                dtype=torch.long
            ),
        }


# ============================================================
# TOKENIZED DATASET LOADING
# ============================================================

def load_tokenized_dataset():
    """Load tokenized data from disk."""

    if not TOKENIZED_DIR.exists():

        raise FileNotFoundError(
            "Tokenized dataset missing. "
            "Run python -m src.preprocessing"
        )

    return load_from_disk(str(TOKENIZED_DIR))


# ============================================================
# TOKENIZATION STATISTICS
# ============================================================

def calculate_statistics(tokenized):

    statistics = {}

    for split_name, dataset in tokenized.items():

        lengths = [
            len(ids)
            for ids in dataset["input_ids"]
        ]

        question_truncated = sum(
            dataset["question_truncated"]
        )

        answer_truncated = sum(
            dataset["answer_truncated"]
        )

        statistics[split_name] = {
            "samples": len(dataset),
            "total_tokens": sum(lengths),
            "min_length": min(lengths),
            "max_length": max(lengths),
            "mean_length": round(
                sum(lengths) / len(lengths), 2
            ),
            "truncated_questions": question_truncated,
            "truncated_answers": answer_truncated,
        }

    save_json(
        statistics,
        RESULTS_DIR / "tokenization_statistics.json"
    )

    return statistics


# ============================================================
# PREPROCESSING TESTS
# ============================================================

def run_tests(tokenizer, tokenized):

    print("\n" + "=" * 65)
    print("PREPROCESSING TESTS")
    print("=" * 65)

    assert tokenizer.pad_token_id is not None

    assert tokenizer.eos_token_id is not None

    print("TOKENIZER TEST: OK")

    example = encode_pair(
        "How are you?",
        "I am doing well, thank you.",
        tokenizer
    )

    assert len(example["input_ids"]) <= MAX_LENGTH

    assert (
        len(example["input_ids"])
        == len(example["labels"])
        == len(example["attention_mask"])
    )

    print("SEQUENCE LENGTH TEST: OK")

    assert example["labels"][0] == IGNORE_INDEX

    assert any(
        label != IGNORE_INDEX
        for label in example["labels"]
    )

    for token, label in zip(
        example["input_ids"],
        example["labels"]
    ):

        assert (
            label == IGNORE_INDEX
            or label == token
        )

    print("ANSWER LABEL MASKING TEST: OK")

    assert (
        example["labels"][-1]
        == tokenizer.eos_token_id
    )

    print("EOS TOKEN TEST: OK")

    long_example = encode_pair(
        "question " * 500,
        "answer " * 500,
        tokenizer
    )

    assert len(long_example["input_ids"]) <= MAX_LENGTH

    assert long_example["question_truncated"]

    assert long_example["answer_truncated"]

    print("TRUNCATION TEST: OK")

    short_example = encode_pair(
        "Hi",
        "Hello",
        tokenizer
    )

    collator = DialogueCollator(
        tokenizer.pad_token_id
    )

    batch = collator([
        example,
        short_example
    ])

    assert batch["input_ids"].shape[0] == 2

    assert (
        batch["input_ids"].shape
        == batch["attention_mask"].shape
        == batch["labels"].shape
    )

    padding_positions = (
        batch["attention_mask"] == 0
    )

    assert padding_positions.any().item()

    assert torch.all(
        batch["labels"][padding_positions]
        == IGNORE_INDEX
    ).item()

    print("DYNAMIC PADDING TEST: OK")

    for split_name, dataset in tokenized.items():

        assert len(dataset) > 0

        for item in dataset.select(
            range(min(32, len(dataset)))
        ):

            assert len(item["input_ids"]) <= MAX_LENGTH

            assert (
                len(item["input_ids"])
                == len(item["labels"])
                == len(item["attention_mask"])
            )

            assert any(
                label != IGNORE_INDEX
                for label in item["labels"]
            )

        print(f"{split_name.upper()} DATASET TEST: OK")

    print("\nTokenization example:")

    print(tokenizer.decode(
        example["input_ids"]
    ))

    print("\nInput shape:")
    print(batch["input_ids"].shape)

    print("Labels shape:")
    print(batch["labels"].shape)

    print("=" * 65)
    print("ALL PREPROCESSING TESTS PASSED")
    print("=" * 65)


# ============================================================
# PREPROCESSING PIPELINE
# ============================================================

def prepare_tokenized_dataset():

    print("=" * 65)
    print("GPT-2 DATASET TOKENIZATION")
    print("=" * 65)

    tokenizer = load_tokenizer()

    print(f"Tokenizer: {tokenizer.__class__.__name__}")
    print(f"Vocabulary size: {len(tokenizer):,}")
    print(f"Maximum sequence length: {MAX_LENGTH}")
    print(f"EOS token ID: {tokenizer.eos_token_id}")
    print(f"PAD token ID: {tokenizer.pad_token_id}")

    tokenizer.save_pretrained(
        str(TOKENIZER_DIR)
    )

    if TOKENIZED_DIR.exists():

        print("\nLoading saved tokenized dataset...")

        tokenized = load_tokenized_dataset()

    else:

        print("\nLoading prepared dialogue pairs...")

        splits = load_splits()

        datasets = DatasetDict({

            split_name: Dataset.from_list(rows)

            for split_name, rows in splits.items()
        })

        tokenized = DatasetDict()

        for split_name, dataset in datasets.items():

            print(
                f"\nTokenizing {split_name}: "
                f"{len(dataset):,} samples"
            )

            tokenized[split_name] = dataset.map(
                tokenize_batch,
                batched=True,
                batch_size=512,
                fn_kwargs={
                    "tokenizer": tokenizer
                },
                remove_columns=dataset.column_names,
                desc=f"Tokenizing {split_name}"
            )

        tokenized.save_to_disk(
            str(TOKENIZED_DIR)
        )

        print(f"\nSaved: {TOKENIZED_DIR}")

    statistics = calculate_statistics(tokenized)

    print("\n" + "=" * 65)
    print("TOKENIZATION STATISTICS")
    print("=" * 65)

    for split_name, values in statistics.items():

        print(f"\n{split_name.upper()}")

        for key, value in values.items():
            print(f"{key}: {value}")

    run_tests(tokenizer, tokenized)

    print("\nTOKENIZATION COMPLETED SUCCESSFULLY")

    return tokenized


if __name__ == "__main__":

    prepare_tokenized_dataset()