"""Automated tests for the GPT-2 chatbot project."""

import math
import random

import numpy as np
import pytest
import torch

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
)

from torch.utils.data import DataLoader

from src.config import (
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    MAX_LENGTH,
    SEED,
)

from src.utils import (
    set_seed,
    save_json,
    load_json,
    calculate_perplexity,
    format_duration,
)

from src import data_loader

from src.data_loader import (
    clean_text,
    split_dialogue_pairs,
    validate_splits,
)

from src.preprocessing import (
    encode_prompt,
    encode_pair,
    tokenize_batch,
    DialogueCollator,
    IGNORE_INDEX,
)

from src.model import (
    count_parameters,
    save_model,
    load_model,
)

from src.inference import generate_response

from src.evaluate import evaluate_model

from main import verify_saved_results


# ============================================================
# TEST FIXTURES
# ============================================================

@pytest.fixture(scope="module")
def tokenizer():
    """Create a small local tokenizer."""

    words = [

        "[UNK]",

        "<|endoftext|>",

        "Question",

        "Answer",

        ":",

        "?",

        ".",

        ",",

        "Hello",

        "Hi",

        "How",

        "are",

        "you",

        "I",

        "am",

        "fine",

        "thank",

        "question",

        "answer",

        "world",

        "good",

        "morning",
    ]

    vocabulary = {

        word: index

        for index, word in enumerate(words)
    }

    backend = Tokenizer(

        WordLevel(

            vocabulary,

            unk_token="[UNK]"
        )
    )

    backend.pre_tokenizer = Whitespace()

    return PreTrainedTokenizerFast(

        tokenizer_object=backend,

        unk_token="[UNK]",

        eos_token="<|endoftext|>",

        pad_token="<|endoftext|>"
    )


@pytest.fixture
def tiny_model(tokenizer):
    """Create a small randomly initialized GPT-2."""

    torch.manual_seed(SEED)

    configuration = GPT2Config(

        vocab_size=len(tokenizer),

        n_positions=128,

        n_ctx=128,

        n_embd=32,

        n_layer=1,

        n_head=2,

        bos_token_id=tokenizer.eos_token_id,

        eos_token_id=tokenizer.eos_token_id,

        pad_token_id=tokenizer.pad_token_id,
    )

    return GPT2LMHeadModel(

        configuration

    ).cpu()


@pytest.fixture
def sample_pairs():

    return [

        {

            "movie_id": f"m{movie}",

            "conversation_id": movie * 3 + index,

            "input": "Hello",

            "target": "Hi",
        }

        for movie in range(20)

        for index in range(3)
    ]


# ============================================================
# CONFIGURATION AND UTILITIES
# ============================================================

def test_configuration():

    assert math.isclose(

        TRAIN_RATIO + VAL_RATIO + TEST_RATIO,

        1.0
    )

    assert 0 < MAX_LENGTH <= 1024


def test_seed_reproducibility():

    set_seed(SEED)

    values_1 = (

        random.random(),

        np.random.rand(),

        torch.rand(3)
    )

    set_seed(SEED)

    assert values_1[0] == random.random()

    assert values_1[1] == np.random.rand()

    assert torch.equal(

        values_1[2],

        torch.rand(3)
    )


def test_json_roundtrip(tmp_path):

    path = tmp_path / "test.json"

    original = {

        "model": "GPT-2",

        "loss": 3.14
    }

    save_json(original, path)

    assert load_json(path) == original


@pytest.mark.parametrize(

    "loss, expected",

    [

        (0.0, 1.0),

        (math.log(10.0), 10.0),

        (math.log(100.0), 100.0),
    ]
)
def test_perplexity(loss, expected):

    assert math.isclose(

        calculate_perplexity(loss),

        expected
    )


def test_perplexity_overflow():

    assert math.isinf(

        calculate_perplexity(1000)
    )


def test_duration_formatting():

    assert format_duration(3661) == "01:01:01"


# ============================================================
# DATASET TESTS
# ============================================================

def test_text_cleaning():

    text = "  <i>Hello</i>    &amp; welcome.  "

    assert clean_text(text) == "Hello & welcome."


def test_dialogue_parsing(tmp_path, monkeypatch):

    lines_path = tmp_path / "movie_lines.txt"

    conversations_path = (

        tmp_path / "movie_conversations.txt"
    )

    lines_path.write_text(

        "L1 +++$+++ u1 +++$+++ m1 +++$+++ A +++$+++ Hello\n"

        "L2 +++$+++ u2 +++$+++ m1 +++$+++ B +++$+++ Hi\n"

        "L3 +++$+++ u1 +++$+++ m1 +++$+++ A +++$+++ How are you?\n",

        encoding="iso-8859-1"
    )

    conversations_path.write_text(

        "u1 +++$+++ u2 +++$+++ m1 +++$+++ ['L1', 'L2', 'L3']\n"

        "u1 +++$+++ u2 +++$+++ m1 +++$+++ invalid\n",

        encoding="iso-8859-1"
    )

    monkeypatch.setattr(

        data_loader,

        "LINES_PATH",

        lines_path
    )

    monkeypatch.setattr(

        data_loader,

        "CONVERSATIONS_PATH",

        conversations_path
    )

    lines = data_loader.load_movie_lines()

    pairs = data_loader.build_dialogue_pairs(

        lines
    )

    assert len(lines) == 3

    assert len(pairs) == 2

    assert pairs[0]["input"] == "Hello"

    assert pairs[0]["target"] == "Hi"

    assert pairs[1]["target"] == "How are you?"


def test_movie_split_independence(sample_pairs):

    splits = split_dialogue_pairs(

        sample_pairs
    )

    validate_splits(

        splits,

        expected_total=len(sample_pairs)
    )

    assert len(splits["train"]) == 48

    assert len(splits["validation"]) == 6

    assert len(splits["test"]) == 6


def test_split_reproducibility(sample_pairs):

    assert (

        split_dialogue_pairs(sample_pairs)

        == split_dialogue_pairs(sample_pairs)
    )


def test_dataset_save_load(

    sample_pairs,

    tmp_path,

    monkeypatch
):

    monkeypatch.setattr(

        data_loader,

        "PROCESSED_DIR",

        tmp_path
    )

    splits = split_dialogue_pairs(

        sample_pairs
    )

    data_loader.save_splits(splits)

    restored = data_loader.load_splits()

    assert restored == splits


# ============================================================
# TOKENIZATION TESTS
# ============================================================

def test_prompt_encoding(tokenizer):

    prompt = encode_prompt(

        "How are you?",

        tokenizer,

        max_prompt_length=32
    )

    prefix = tokenizer.encode(

        "Question:",

        add_special_tokens=False
    )

    suffix = tokenizer.encode(

        "\nAnswer:",

        add_special_tokens=False
    )

    assert prompt[:len(prefix)] == prefix

    assert prompt[-len(suffix):] == suffix


def test_prompt_truncation(tokenizer):

    prompt = encode_prompt(

        "question " * 500,

        tokenizer,

        max_prompt_length=32
    )

    assert len(prompt) == 32


def test_dialogue_encoding(tokenizer):

    item = encode_pair(

        "Hello",

        "Hi",

        tokenizer
    )

    assert (

        len(item["input_ids"])

        == len(item["attention_mask"])

        == len(item["labels"])
    )

    assert len(item["input_ids"]) <= MAX_LENGTH


def test_answer_masking(tokenizer):

    item = encode_pair(

        "How are you?",

        "I am fine.",

        tokenizer
    )

    prompt = encode_prompt(

        "How are you?",

        tokenizer
    )

    prompt_length = len(prompt)

    assert all(

        label == IGNORE_INDEX

        for label in item["labels"][:prompt_length]
    )

    assert (

        item["labels"][prompt_length:]

        == item["input_ids"][prompt_length:]
    )


def test_eos_token(tokenizer):

    item = encode_pair(

        "Hello",

        "Hi",

        tokenizer
    )

    assert (

        item["labels"][-1]

        == tokenizer.eos_token_id
    )


def test_long_dialogue_truncation(tokenizer):

    item = encode_pair(

        "question " * 500,

        "answer " * 500,

        tokenizer
    )

    assert len(item["input_ids"]) <= MAX_LENGTH

    assert item["question_truncated"]

    assert item["answer_truncated"]

    assert (

        item["labels"][-1]

        != tokenizer.eos_token_id
    )


def test_batch_tokenization(tokenizer):

    inputs = {

        "input": ["Hello", "How are you?"],

        "target": ["Hi", "I am fine."]
    }

    batch = tokenize_batch(

        inputs,

        tokenizer
    )

    assert len(batch["input_ids"]) == 2

    expected = encode_pair(

        "Hello",

        "Hi",

        tokenizer
    )

    for key in expected:

        assert batch[key][0] == expected[key]


def test_dynamic_padding(tokenizer):

    examples = [

        encode_pair(

            "Hi",

            "Hello",

            tokenizer
        ),

        encode_pair(

            "How are you?",

            "I am fine, thank you.",

            tokenizer
        ),
    ]

    collator = DialogueCollator(

        tokenizer.pad_token_id
    )

    batch = collator(examples)

    assert batch["input_ids"].shape[0] == 2

    assert batch["input_ids"].shape[1] % 8 == 0

    assert (

        batch["input_ids"].shape

        == batch["labels"].shape

        == batch["attention_mask"].shape
    )

    padding = batch["attention_mask"] == 0

    assert padding.any().item()

    assert torch.all(

        batch["labels"][padding]

        == IGNORE_INDEX
    ).item()

    # Real EOS tokens must remain trainable targets.

    for index, item in enumerate(examples):

        eos_position = len(item["input_ids"]) - 1

        assert (

            batch["labels"][index, eos_position].item()

            == tokenizer.eos_token_id
        )


# ============================================================
# MODEL TESTS
# ============================================================

def test_model_parameters(tiny_model):

    total, trainable = count_parameters(

        tiny_model
    )

    assert total > 0

    assert total == trainable


def test_model_forward_pass(

    tiny_model,

    tokenizer
):

    item = encode_pair(

        "Hello",

        "Hi",

        tokenizer
    )

    batch = DialogueCollator(

        tokenizer.pad_token_id

    )([item])

    with torch.no_grad():

        outputs = tiny_model(

            **batch,

            use_cache=False
        )

    assert (

        outputs.logits.shape[-1]

        == len(tokenizer)
    )

    assert torch.isfinite(

        outputs.loss
    ).item()


def test_training_step(

    tiny_model,

    tokenizer
):

    tiny_model.train()

    optimizer = torch.optim.AdamW(

        tiny_model.parameters(),

        lr=0.001
    )

    item = encode_pair(

        "How are you?",

        "I am fine.",

        tokenizer
    )

    batch = DialogueCollator(

        tokenizer.pad_token_id

    )([item])

    before = (

        tiny_model.get_input_embeddings()

        .weight.detach().clone()
    )

    optimizer.zero_grad()

    output = tiny_model(

        **batch,

        use_cache=False
    )

    output.loss.backward()

    assert all(

        torch.isfinite(parameter.grad).all().item()

        for parameter in tiny_model.parameters()

        if parameter.grad is not None
    )

    optimizer.step()

    after = (

        tiny_model.get_input_embeddings()

        .weight.detach()
    )

    assert not torch.equal(

        before,

        after
    )


def test_tied_model_weights(tiny_model):

    assert (

        tiny_model.get_input_embeddings()

        .weight.data_ptr()

        == tiny_model.get_output_embeddings()

        .weight.data_ptr()
    )


def test_model_save_load(

    tiny_model,

    tokenizer,

    tmp_path
):

    save_model(

        tiny_model,

        tokenizer,

        tmp_path
    )

    restored_tokenizer = (

        PreTrainedTokenizerFast.from_pretrained(

            str(tmp_path)
        )
    )

    restored_model = load_model(

        model_name_or_path=tmp_path,

        tokenizer=restored_tokenizer,

        device=torch.device("cpu")
    )

    for original, restored in zip(

        tiny_model.parameters(),

        restored_model.parameters()
    ):

        assert torch.equal(

            original,

            restored
        )


# ============================================================
# EVALUATION TESTS
# ============================================================

def test_model_evaluation(

    tiny_model,

    tokenizer
):

    examples = [

        encode_pair(

            "Hello",

            "Hi",

            tokenizer
        ),

        encode_pair(

            "How are you?",

            "I am fine.",

            tokenizer
        ),
    ]

    loader = DataLoader(

        examples,

        batch_size=2,

        shuffle=False,

        collate_fn=DialogueCollator(

            tokenizer.pad_token_id
        )
    )

    metrics = evaluate_model(

        tiny_model,

        loader,

        "Tiny GPT-2"
    )

    expected_tokens = sum(

        label != IGNORE_INDEX

        for item in examples

        for label in item["labels"][1:]
    )

    assert metrics["test_samples"] == 2

    assert metrics["target_tokens"] == expected_tokens

    assert math.isfinite(

        metrics["test_loss"]
    )

    assert math.isfinite(

        metrics["perplexity"]
    )

    assert 0 <= metrics["token_accuracy"] <= 100


# ============================================================
# INFERENCE TESTS
# ============================================================

def test_response_generation(

    tiny_model,

    tokenizer
):

    result = generate_response(

        "Hello",

        tiny_model,

        tokenizer,

        max_new_tokens=8,

        do_sample=False
    )

    assert isinstance(

        result["response"],

        str
    )

    assert 0 < result["generated_tokens"] <= 8

    assert result["generation_seconds"] >= 0


def test_empty_question(tokenizer):

    with pytest.raises(ValueError):

        generate_response(

            "   ",

            None,

            tokenizer
        )


# ============================================================
# SAVED RESULTS INTEGRATION TEST
# ============================================================

def test_saved_project_results():

    reports = verify_saved_results()

    assert reports["files"] == 13

    assert reports["questions"] > 0

    assert reports["best_epoch"] > 0