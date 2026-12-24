"""GPT-2 model loading, validation and saving."""

from contextlib import nullcontext
from pathlib import Path

import torch

from transformers import AutoModelForCausalLM

from src.config import (
    MODEL_NAME,
    DEVICE,
    USE_BF16,
    USE_FP16,
    FINAL_MODEL_DIR,
    MAX_LENGTH,
)

from src.preprocessing import (
    load_tokenizer,
    encode_pair,
    encode_prompt,
    DialogueCollator,
)

from src.utils import set_seed, get_gpu_memory


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(
    model_name_or_path=MODEL_NAME,
    tokenizer=None,
    device=DEVICE
):
    """Load pretrained or fine-tuned GPT-2."""

    if tokenizer is None:
        tokenizer = load_tokenizer()

    model = AutoModelForCausalLM.from_pretrained(
        str(model_name_or_path),
        use_safetensors=True
    )

    model.config.pad_token_id = tokenizer.pad_token_id

    model.config.eos_token_id = tokenizer.eos_token_id

    model.generation_config.pad_token_id = (
        tokenizer.pad_token_id
    )

    model.generation_config.eos_token_id = (
        tokenizer.eos_token_id
    )

    model.to(device)

    return model


# ============================================================
# MODEL SAVING
# ============================================================

def save_model(
    model,
    tokenizer,
    output_dir=FINAL_MODEL_DIR
):
    """Save model weights and tokenizer."""

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model.save_pretrained(
        str(output_dir),
        safe_serialization=True
    )

    tokenizer.save_pretrained(
        str(output_dir)
    )

    print(f"Model saved: {output_dir}")


# ============================================================
# PARAMETER COUNT
# ============================================================

def count_parameters(model):
    """Count total and trainable model parameters."""

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total, trainable


# ============================================================
# MODEL INFORMATION
# ============================================================

def get_model_info(model):

    total, trainable = count_parameters(model)

    memory_mb = sum(
        parameter.numel()
        * parameter.element_size()

        for parameter in model.parameters()

    ) / 1024**2

    return {
        "architecture": model.__class__.__name__,
        "model_type": model.config.model_type,
        "vocabulary_size": model.config.vocab_size,
        "hidden_size": model.config.n_embd,
        "transformer_layers": model.config.n_layer,
        "attention_heads": model.config.n_head,
        "context_length": model.config.n_positions,
        "total_parameters": total,
        "trainable_parameters": trainable,
        "parameter_memory_mb": round(memory_mb, 2),
        "device": str(next(model.parameters()).device),
    }


def print_model_info(model):

    information = get_model_info(model)

    print("=" * 65)
    print("GPT-2 MODEL INFORMATION")
    print("=" * 65)

    for key, value in information.items():

        label = key.replace("_", " ").capitalize()

        print(f"{label}: {value}")

    print("=" * 65)


# ============================================================
# MIXED PRECISION
# ============================================================

def autocast_context(device=DEVICE):
    """Return an autocast context when supported."""

    device = torch.device(device)

    if device.type == "cuda":

        if USE_BF16:

            return torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16
            )

        if USE_FP16:

            return torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            )

    return nullcontext()


# ============================================================
# MODEL TESTS
# ============================================================

def run_model_tests(model, tokenizer):

    device = next(model.parameters()).device

    print("\n" + "=" * 65)
    print("RUNNING GPT-2 MODEL TESTS")
    print("=" * 65)

    # Architecture validation

    assert model.config.model_type == "gpt2"

    assert model.config.n_positions >= MAX_LENGTH

    assert (
        model.get_input_embeddings().num_embeddings
        == len(tokenizer)
    )

    total, trainable = count_parameters(model)

    assert total > 0
    assert total == trainable

    print("MODEL ARCHITECTURE TEST: OK")
    print("TRAINABLE PARAMETERS TEST: OK")

    # Prepare training batch

    examples = [
        encode_pair(
            "How are you?",
            "I am fine, thank you.",
            tokenizer
        ),
        encode_pair(
            "What is your name?",
            "My name is Alex.",
            tokenizer
        ),
    ]

    collator = DialogueCollator(
        tokenizer.pad_token_id
    )

    batch = collator(examples)

    batch = {
        name: tensor.to(device)
        for name, tensor in batch.items()
    }

    print(f"Input shape: {batch['input_ids'].shape}")

    print(f"Labels shape: {batch['labels'].shape}")

    # Forward pass

    model.eval()

    with torch.no_grad():

        output = model(
            **batch,
            use_cache=False
        )

    assert output.logits.ndim == 3

    assert (
        output.logits.shape[-1]
        == len(tokenizer)
    )

    assert torch.isfinite(
        output.logits
    ).all().item()

    assert torch.isfinite(
        output.loss
    ).item()

    print(f"Output shape: {output.logits.shape}")

    print(f"Initial loss: {output.loss.item():.6f}")

    print("FORWARD PASS TEST: OK")
    print("LOSS FUNCTION TEST: OK")

    del output

    # Backward pass with mixed precision

    model.train()
    model.zero_grad(set_to_none=True)

    with autocast_context(device):

        output = model(
            **batch,
            use_cache=False
        )

        loss = output.loss

    assert torch.isfinite(loss).item()

    loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    assert gradients

    assert all(
        torch.isfinite(gradient).all().item()
        for gradient in gradients
    )

    print(f"Mixed precision loss: {loss.item():.6f}")

    print(f"Logits dtype: {output.logits.dtype}")

    print("BACKWARD PASS TEST: OK")
    print("GRADIENT FINITENESS TEST: OK")

    if device.type == "cuda" and (
        USE_BF16 or USE_FP16
    ):

        expected_dtype = (
            torch.bfloat16
            if USE_BF16
            else torch.float16
        )

        assert output.logits.dtype == expected_dtype

        print("MIXED PRECISION TEST: OK")

    model.zero_grad(set_to_none=True)

    del gradients, output, loss

    # Text generation test

    model.eval()

    question = "Hello, how are you?"

    prompt_ids = encode_prompt(
        question,
        tokenizer,
        max_prompt_length=80
    )

    input_ids = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device
    )

    attention_mask = torch.ones_like(
        input_ids
    )

    with torch.inference_mode():

        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=16,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True
        )

    generated_ids = generated[
        0,
        input_ids.shape[1]:
    ]

    assert generated_ids.numel() > 0

    assert generated_ids.numel() <= 16

    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    ).strip()

    print("\nPRETRAINED MODEL GENERATION EXAMPLE")

    print(f"Question: {question}")
    print(f"Answer: {response}")

    print("\nTEXT GENERATION TEST: OK")

    print("\nGPU memory:")
    print(get_gpu_memory())

    print("=" * 65)
    print("ALL MODEL TESTS PASSED")
    print("MODEL MODULE COMPLETED SUCCESSFULLY")
    print("=" * 65)


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed()

    print("=" * 65)
    print("LOADING PRETRAINED GPT-2")
    print("=" * 65)

    tokenizer = load_tokenizer()

    model = load_model(
        tokenizer=tokenizer
    )

    print_model_info(model)

    run_model_tests(
        model,
        tokenizer
    )


if __name__ == "__main__":

    main()