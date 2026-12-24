"""Independent evaluation of pretrained and fine-tuned GPT-2."""

import gc
import math
import time

import pandas as pd
import torch
import torch.nn.functional as F

from safetensors import safe_open

from torch.utils.data import DataLoader

from tqdm import tqdm

from src.config import (
    DEVICE,
    MODEL_NAME,
    FINAL_MODEL_DIR,
    CHECKPOINT_DIR,
    RESULTS_DIR,
    EVAL_BATCH_SIZE,
    NUM_WORKERS,
)

from src.preprocessing import (
    load_tokenizer,
    load_tokenized_dataset,
    DialogueCollator,
)

from src.model import (
    load_model,
    autocast_context,
)

from src.utils import (
    set_seed,
    load_json,
    save_json,
    calculate_perplexity,
)


# ============================================================
# CHECKPOINT VALIDATION
# ============================================================

def verify_final_checkpoint():
    """Compare final weights with the best training checkpoint."""

    summary = load_json(
        RESULTS_DIR / "training_summary.json"
    )

    checkpoint_name = summary["best_checkpoint"]

    if not checkpoint_name:
        raise ValueError("Best checkpoint is undefined.")

    best_path = (

        CHECKPOINT_DIR
        / "gpt2"
        / checkpoint_name
        / "model.safetensors"
    )

    final_path = (

        FINAL_MODEL_DIR
        / "model.safetensors"
    )

    if not best_path.exists():
        raise FileNotFoundError(best_path)

    if not final_path.exists():
        raise FileNotFoundError(final_path)

    print("=" * 65)
    print("FINAL CHECKPOINT VALIDATION")
    print("=" * 65)

    print(f"Best checkpoint: {checkpoint_name}")

    with safe_open(

        str(best_path),
        framework="pt",
        device="cpu"

    ) as best_file:

        with safe_open(

            str(final_path),
            framework="pt",
            device="cpu"

        ) as final_file:

            best_keys = set(best_file.keys())

            final_keys = set(final_file.keys())

            assert best_keys == final_keys, (
                "Checkpoint parameter names differ."
            )

            for key in tqdm(

                sorted(best_keys),

                desc="Verifying model weights"
            ):

                best_tensor = best_file.get_tensor(key)

                final_tensor = final_file.get_tensor(key)

                assert best_tensor.shape == final_tensor.shape

                assert torch.equal(

                    best_tensor,

                    final_tensor

                ), f"Different model weights: {key}"

    print("BEST CHECKPOINT WEIGHTS TEST: OK")

    print("=" * 65)


# ============================================================
# TEST DATA LOADER
# ============================================================

def create_test_loader(dataset, tokenizer):

    collator = DialogueCollator(

        tokenizer.pad_token_id
    )

    return DataLoader(

        dataset,

        batch_size=EVAL_BATCH_SIZE,

        shuffle=False,

        collate_fn=collator,

        num_workers=NUM_WORKERS,

        pin_memory=(DEVICE.type == "cuda")
    )


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(
    model,
    dataloader,
    model_label
):
    """Calculate token-weighted language modeling metrics."""

    model.eval()

    device = next(model.parameters()).device

    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0
    total_samples = 0

    # GPT-2 uses tied input and output embedding weights.

    assert (

        model.get_input_embeddings().weight.data_ptr()

        == model.get_output_embeddings().weight.data_ptr()
    )

    print("TIED MODEL WEIGHTS TEST: OK")

    if device.type == "cuda":

        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():

        for batch in tqdm(

            dataloader,

            desc=f"Evaluating {model_label}"
        ):

            input_ids = batch["input_ids"].to(device)

            attention_mask = batch[
                "attention_mask"
            ].to(device)

            labels = batch["labels"].to(device)

            with autocast_context(device):

                outputs = model(

                    input_ids=input_ids,

                    attention_mask=attention_mask,

                    use_cache=False
                )

            # GPT-2 predicts the next token.

            logits = outputs.logits[:, :-1, :]

            targets = labels[:, 1:]

            valid_mask = targets != -100

            token_count = int(

                valid_mask.sum().item()
            )

            if token_count == 0:
                continue

            # Sum cross-entropy over target tokens only.

            loss_sum = F.cross_entropy(

                logits.float().reshape(
                    -1,
                    logits.shape[-1]
                ),

                targets.reshape(-1),

                ignore_index=-100,

                reduction="sum"
            )

            predictions = logits.argmax(dim=-1)

            correct = (

                (predictions == targets)
                & valid_mask

            ).sum().item()

            total_loss += float(loss_sum.item())

            total_tokens += token_count

            correct_tokens += int(correct)

            total_samples += int(input_ids.shape[0])

    if device.type == "cuda":

        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    if total_tokens == 0:

        raise ValueError("No valid target tokens.")

    mean_loss = total_loss / total_tokens

    perplexity = calculate_perplexity(
        mean_loss
    )

    token_accuracy = (

        correct_tokens
        / total_tokens
        * 100
    )

    assert math.isfinite(mean_loss)

    assert math.isfinite(perplexity)

    assert 0 <= token_accuracy <= 100

    assert total_samples == len(dataloader.dataset)

    return {

        "model": model_label,

        "test_samples": total_samples,

        "target_tokens": total_tokens,

        "correct_tokens": correct_tokens,

        "test_loss": mean_loss,

        "perplexity": perplexity,

        "token_accuracy": token_accuracy,

        "evaluation_seconds": elapsed,

        "samples_per_second": (

            total_samples / elapsed
        ),

        "tokens_per_second": (

            total_tokens / elapsed
        ),
    }


# ============================================================
# RESULTS DISPLAY
# ============================================================

def print_results(metrics):

    print("\n" + "-" * 65)

    print(f"Model: {metrics['model']}")

    print(f"Test samples: {metrics['test_samples']:,}")

    print(f"Target tokens: {metrics['target_tokens']:,}")

    print(f"Correct tokens: {metrics['correct_tokens']:,}")

    print(f"Test loss: {metrics['test_loss']:.6f}")

    print(f"Perplexity: {metrics['perplexity']:.4f}")

    print(

        f"Token accuracy: "

        f"{metrics['token_accuracy']:.2f}%"
    )

    print(

        f"Evaluation time: "

        f"{metrics['evaluation_seconds']:.2f}s"
    )

    print(

        f"Samples per second: "

        f"{metrics['samples_per_second']:.2f}"
    )

    print(

        f"Target tokens per second: "

        f"{metrics['tokens_per_second']:.2f}"
    )

    print("-" * 65)

    print("METRIC VALIDATION TEST: OK")


# ============================================================
# SINGLE MODEL EVALUATION
# ============================================================

def run_single_evaluation(

    model_path,

    model_label,

    tokenizer,

    test_loader
):

    print("\n" + "=" * 65)

    print(f"EVALUATING: {model_label}")

    print("=" * 65)

    model = load_model(

        model_name_or_path=model_path,

        tokenizer=tokenizer
    )

    metrics = evaluate_model(

        model,

        test_loader,

        model_label
    )

    print_results(metrics)

    del model

    gc.collect()

    if DEVICE.type == "cuda":

        torch.cuda.empty_cache()

    return metrics


# ============================================================
# COMPARATIVE EVALUATION
# ============================================================

def run_evaluation():

    set_seed()

    verify_final_checkpoint()

    tokenizer = load_tokenizer()

    dataset = load_tokenized_dataset()

    test_dataset = dataset["test"]

    test_loader = create_test_loader(

        test_dataset,

        tokenizer
    )

    print("=" * 65)

    print("GPT-2 INDEPENDENT TEST EVALUATION")

    print("=" * 65)

    print(f"Device: {DEVICE}")

    print(f"Test samples: {len(test_dataset):,}")

    print(f"Batch size: {EVAL_BATCH_SIZE}")

    print(f"Test batches: {len(test_loader)}")

    baseline = run_single_evaluation(

        MODEL_NAME,

        "Pretrained GPT-2",

        tokenizer,

        test_loader
    )

    finetuned = run_single_evaluation(

        FINAL_MODEL_DIR,

        "Fine-tuned GPT-2",

        tokenizer,

        test_loader
    )

    assert (

        baseline["test_samples"]

        == finetuned["test_samples"]
    )

    assert (

        baseline["target_tokens"]

        == finetuned["target_tokens"]
    )

    print("PAIRED TEST DATA VALIDATION: OK")

    dataframe = pd.DataFrame([

        baseline,

        finetuned
    ])

    csv_path = RESULTS_DIR / "test_comparison.csv"

    dataframe.to_csv(

        csv_path,

        index=False
    )

    loss_reduction = (

        (
            baseline["test_loss"]

            - finetuned["test_loss"]
        )

        / baseline["test_loss"]
        * 100
    )

    perplexity_reduction = (

        (
            baseline["perplexity"]

            - finetuned["perplexity"]
        )

        / baseline["perplexity"]
        * 100
    )

    accuracy_gain = (

        finetuned["token_accuracy"]

        - baseline["token_accuracy"]
    )

    comparison = {

        "baseline": baseline,

        "finetuned": finetuned,

        "loss_reduction_percent": loss_reduction,

        "perplexity_reduction_percent": (

            perplexity_reduction
        ),

        "token_accuracy_gain_pp": accuracy_gain,
    }

    save_json(

        comparison,

        RESULTS_DIR / "test_comparison.json"
    )

    print("\n" + "=" * 65)

    print("FINAL TEST COMPARISON")

    print("=" * 65)

    columns = [

        "model",

        "test_loss",

        "perplexity",

        "token_accuracy",
    ]

    print(

        dataframe[columns]
        .round(4)
        .to_string(index=False)
    )

    print("-" * 65)

    print(

        f"Test loss reduction: "

        f"{loss_reduction:.2f}%"
    )

    print(

        f"Perplexity reduction: "

        f"{perplexity_reduction:.2f}%"
    )

    print(

        f"Token accuracy gain: "

        f"{accuracy_gain:+.2f} p.p."
    )

    print(f"\nSaved: {csv_path}")

    print("=" * 65)
    print("ALL EVALUATION TESTS PASSED")
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 65)

    return comparison


if __name__ == "__main__":

    run_evaluation()