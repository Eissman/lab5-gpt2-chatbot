"""GPT-2 fine-tuning using Hugging Face Trainer."""

import argparse
import math

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch

from transformers import Trainer, TrainingArguments

from transformers.trainer_utils import get_last_checkpoint

from src.config import (
    DEVICE,
    SEED,
    EPOCHS,
    TRAIN_BATCH_SIZE,
    EVAL_BATCH_SIZE,
    GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    ADAM_BETA1,
    ADAM_BETA2,
    ADAM_EPSILON,
    WARMUP_RATIO,
    MAX_GRAD_NORM,
    LOGGING_STEPS,
    SAVE_TOTAL_LIMIT,
    NUM_WORKERS,
    USE_BF16,
    USE_FP16,
    CHECKPOINT_DIR,
    FINAL_MODEL_DIR,
    RESULTS_DIR,
    LOG_DIR,
    create_directories,
)

from src.preprocessing import (
    load_tokenizer,
    load_tokenized_dataset,
    DialogueCollator,
)

from src.model import (
    load_model,
    save_model,
    count_parameters,
)

from src.utils import (
    set_seed,
    save_json,
    load_json,
    calculate_perplexity,
    format_duration,
    get_gpu_memory,
)


# ============================================================
# TRAINING PATHS
# ============================================================

TRAINING_DIR = CHECKPOINT_DIR / "gpt2"

TRAINING_LOG_DIR = LOG_DIR / "gpt2"

HISTORY_PATH = RESULTS_DIR / "training_history.csv"

SUMMARY_PATH = RESULTS_DIR / "training_summary.json"

BASELINE_PATH = RESULTS_DIR / "pretrained_validation.json"


# ============================================================
# TRAINING ARGUMENTS
# ============================================================

def create_training_arguments(
    output_dir,
    logging_dir,
    smoke=False
):
    """Configure Hugging Face Trainer."""

    return TrainingArguments(

        output_dir=str(output_dir),

        num_train_epochs=1 if smoke else EPOCHS,

        per_device_train_batch_size=TRAIN_BATCH_SIZE,

        per_device_eval_batch_size=EVAL_BATCH_SIZE,

        gradient_accumulation_steps=(
            GRADIENT_ACCUMULATION_STEPS
        ),

        learning_rate=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY,

        adam_beta1=ADAM_BETA1,

        adam_beta2=ADAM_BETA2,

        adam_epsilon=ADAM_EPSILON,

        optim="adamw_torch",

        lr_scheduler_type="linear",

        warmup_ratio=WARMUP_RATIO,

        max_grad_norm=MAX_GRAD_NORM,

        bf16=USE_BF16,

        fp16=USE_FP16,

        eval_strategy=(
            "no" if smoke else "epoch"
        ),

        save_strategy=(
            "no" if smoke else "epoch"
        ),

        save_total_limit=SAVE_TOTAL_LIMIT,

        save_safetensors=True,

        save_only_model=False,

        load_best_model_at_end=not smoke,

        metric_for_best_model=(
            None if smoke else "eval_loss"
        ),

        greater_is_better=False,

        logging_strategy="steps",

        logging_steps=(
            1 if smoke else LOGGING_STEPS
        ),

        logging_first_step=True,

        logging_dir=str(logging_dir),

        report_to=(
            [] if smoke else ["tensorboard"]
        ),

        prediction_loss_only=True,

        remove_unused_columns=True,

        dataloader_num_workers=NUM_WORKERS,

        dataloader_pin_memory=(
            DEVICE.type == "cuda"
        ),

        seed=SEED,

        data_seed=SEED,

        use_cpu=(DEVICE.type == "cpu"),

        disable_tqdm=False,
    )


# ============================================================
# TRAINER INITIALIZATION
# ============================================================

def create_trainer(
    model,
    tokenizer,
    train_dataset,
    validation_dataset,
    arguments
):
    """Initialize the language model trainer."""

    collator = DialogueCollator(
        tokenizer.pad_token_id
    )

    model.config.use_cache = False

    trainer = Trainer(

        model=model,

        args=arguments,

        train_dataset=train_dataset,

        eval_dataset=validation_dataset,

        data_collator=collator,

        processing_class=tokenizer,
    )

    return trainer


# ============================================================
# TRAINING HISTORY
# ============================================================

def save_training_history(trainer):

    history = []

    for entry in trainer.state.log_history:

        if (
            "loss" not in entry
            and "eval_loss" not in entry
        ):
            continue

        validation_loss = entry.get(
            "eval_loss"
        )

        history.append({

            "step": entry.get("step"),

            "epoch": entry.get("epoch"),

            "train_loss": entry.get("loss"),

            "validation_loss": validation_loss,

            "validation_perplexity": (
                calculate_perplexity(
                    validation_loss
                )
                if validation_loss is not None
                else None
            ),

            "learning_rate": entry.get(
                "learning_rate"
            ),

            "gradient_norm": entry.get(
                "grad_norm"
            ),
        })

    dataframe = pd.DataFrame(history)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataframe.to_csv(
        HISTORY_PATH,
        index=False
    )

    print(f"Training history saved: {HISTORY_PATH}")

    return dataframe


# ============================================================
# PRETRAINED MODEL EVALUATION
# ============================================================

def evaluate_pretrained_model(trainer):

    print("\n" + "=" * 65)
    print("PRETRAINED MODEL VALIDATION")
    print("=" * 65)

    metrics = trainer.evaluate(
        metric_key_prefix="pretrained"
    )

    loss = float(
        metrics["pretrained_loss"]
    )

    result = {

        "model": "GPT-2 pretrained",

        "validation_loss": loss,

        "validation_perplexity": (
            calculate_perplexity(loss)
        ),

        "validation_samples": len(
            trainer.eval_dataset
        ),
    }

    save_json(
        result,
        BASELINE_PATH
    )

    print(
        f"Validation loss: "
        f"{result['validation_loss']:.6f}"
    )

    print(
        f"Validation perplexity: "
        f"{result['validation_perplexity']:.4f}"
    )

    print(f"Saved: {BASELINE_PATH}")

    return result


# ============================================================
# SMOKE TEST
# ============================================================

def run_smoke_test():

    set_seed()

    print("=" * 65)
    print("GPT-2 TRAINING SMOKE TEST")
    print("=" * 65)

    tokenizer = load_tokenizer()

    dataset = load_tokenized_dataset()

    train_dataset = dataset["train"].select(
        range(min(128, len(dataset["train"])))
    )

    validation_dataset = dataset[
        "validation"
    ].select(
        range(min(64, len(dataset["validation"])))
    )

    model = load_model(
        tokenizer=tokenizer
    )

    total, trainable = count_parameters(model)

    print(f"Device: {DEVICE}")
    print(f"Train samples: {len(train_dataset)}")

    print(
        f"Validation samples: "
        f"{len(validation_dataset)}"
    )

    print(f"Trainable parameters: {trainable:,}")
    print(f"BF16 enabled: {USE_BF16}")
    print(f"FP16 enabled: {USE_FP16}")

    weights_before = (

        model.get_input_embeddings()
        .weight[0]
        .detach()
        .cpu()
        .clone()
    )

    if DEVICE.type == "cuda":

        torch.cuda.reset_peak_memory_stats()

    with TemporaryDirectory() as directory:

        temporary_dir = Path(directory)

        arguments = create_training_arguments(

            output_dir=temporary_dir / "checkpoints",

            logging_dir=temporary_dir / "logs",

            smoke=True
        )

        trainer = create_trainer(

            model=model,

            tokenizer=tokenizer,

            train_dataset=train_dataset,

            validation_dataset=validation_dataset,

            arguments=arguments
        )

        print("\nStarting smoke training...")

        output = trainer.train()

        metrics = trainer.evaluate()

        weights_after = (

            model.get_input_embeddings()
            .weight[0]
            .detach()
            .cpu()
            .clone()
        )

        train_loss = float(
            output.training_loss
        )

        validation_loss = float(
            metrics["eval_loss"]
        )

        assert math.isfinite(train_loss)

        assert math.isfinite(validation_loss)

        assert trainer.state.global_step > 0

        assert not torch.equal(
            weights_before,
            weights_after
        )

        print("\n" + "=" * 65)
        print("SMOKE TEST RESULTS")
        print("=" * 65)

        print(
            f"Training steps: "
            f"{trainer.state.global_step}"
        )

        print(f"Training loss: {train_loss:.6f}")

        print(
            f"Validation loss: "
            f"{validation_loss:.6f}"
        )

        print(

            f"Validation perplexity: "

            f"{calculate_perplexity(validation_loss):.4f}"
        )

        print("\nGPU memory:")
        print(get_gpu_memory())

        print("\nTRAINING STEP TEST: OK")
        print("WEIGHT UPDATE TEST: OK")
        print("VALIDATION STEP TEST: OK")
        print("LOSS FINITENESS TEST: OK")

        del trainer

    print("=" * 65)
    print("ALL TRAINING SMOKE TESTS PASSED")
    print("TRAINING MODULE READY")
    print("=" * 65)


# ============================================================
# FULL FINE-TUNING
# ============================================================

def train_model(resume=False):

    create_directories()

    set_seed()

    last_checkpoint = None

    if TRAINING_DIR.exists():

        last_checkpoint = get_last_checkpoint(
            str(TRAINING_DIR)
        )

    if FINAL_MODEL_DIR.exists():

        raise FileExistsError(

            "Final model already exists. "

            "Back up the previous model before retraining."
        )

    if last_checkpoint and not resume:

        raise FileExistsError(

            "Training checkpoint already exists. "

            "Use --resume to continue training."
        )

    if resume and not last_checkpoint:

        raise FileNotFoundError(
            "No checkpoint available for resuming."
        )

    tokenizer = load_tokenizer()

    dataset = load_tokenized_dataset()

    model = load_model(
        tokenizer=tokenizer
    )

    total, trainable = count_parameters(model)

    print("=" * 65)
    print("GPT-2 FULL FINE-TUNING")
    print("=" * 65)

    print(f"Device: {DEVICE}")
    print(f"Epochs: {EPOCHS}")

    print(
        f"Train samples: "
        f"{len(dataset['train']):,}"
    )

    print(
        f"Validation samples: "
        f"{len(dataset['validation']):,}"
    )

    print(
        f"Trainable parameters: "
        f"{trainable:,}"
    )

    print(f"Learning rate: {LEARNING_RATE}")

    print(f"Batch size: {TRAIN_BATCH_SIZE}")

    print(
        f"Gradient accumulation: "
        f"{GRADIENT_ACCUMULATION_STEPS}"
    )

    print(f"BF16: {USE_BF16}")

    arguments = create_training_arguments(

        output_dir=TRAINING_DIR,

        logging_dir=TRAINING_LOG_DIR
    )

    trainer = create_trainer(

        model=model,

        tokenizer=tokenizer,

        train_dataset=dataset["train"],

        validation_dataset=dataset["validation"],

        arguments=arguments
    )

    if resume and BASELINE_PATH.exists():

        baseline = load_json(
            BASELINE_PATH
        )

    else:

        baseline = evaluate_pretrained_model(
            trainer
        )

    print("\n" + "=" * 65)
    print("FINE-TUNING STARTED")
    print("=" * 65)

    if resume:

        print(
            f"Resuming from: {last_checkpoint}"
        )

    if DEVICE.type == "cuda":

        torch.cuda.reset_peak_memory_stats()

    output = trainer.train(

        resume_from_checkpoint=(
            last_checkpoint if resume else None
        )
    )

    save_training_history(trainer)

    # Trainer has restored the best validation checkpoint.

    best_metrics = trainer.evaluate()

    best_loss = float(
        best_metrics["eval_loss"]
    )

    best_perplexity = calculate_perplexity(
        best_loss
    )

    model.config.use_cache = True

    model.eval()

    save_model(
        model,
        tokenizer,
        FINAL_MODEL_DIR
    )

    best_checkpoint = (
        trainer.state.best_model_checkpoint
    )

    runtime = float(
        output.metrics.get(
            "train_runtime",
            0.0
        )
    )

    summary = {

        "model": "GPT-2 fine-tuned",

        "epochs": EPOCHS,

        "completed_epoch": (
            trainer.state.epoch
        ),

        "training_steps": (
            trainer.state.global_step
        ),

        "training_samples": len(
            dataset["train"]
        ),

        "validation_samples": len(
            dataset["validation"]
        ),

        "trainable_parameters": trainable,

        "learning_rate": LEARNING_RATE,

        "batch_size": TRAIN_BATCH_SIZE,

        "gradient_accumulation_steps": (
            GRADIENT_ACCUMULATION_STEPS
        ),

        "training_loss": float(
            output.training_loss
        ),

        "pretrained_validation_loss": (
            baseline["validation_loss"]
        ),

        "pretrained_validation_perplexity": (
            baseline["validation_perplexity"]
        ),

        "finetuned_validation_loss": best_loss,

        "finetuned_validation_perplexity": (
            best_perplexity
        ),

        "best_checkpoint": (

            Path(best_checkpoint).name

            if best_checkpoint is not None

            else None
        ),

        "training_runtime_seconds": runtime,

        "resumed": resume,

        "gpu_memory": get_gpu_memory(),
    }

    save_json(
        summary,
        SUMMARY_PATH
    )

    print("\n" + "=" * 65)
    print("FINE-TUNING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(

        f"Pretrained validation loss: "

        f"{baseline['validation_loss']:.6f}"
    )

    print(

        f"Fine-tuned validation loss: "

        f"{best_loss:.6f}"
    )

    print(

        f"Pretrained perplexity: "

        f"{baseline['validation_perplexity']:.4f}"
    )

    print(

        f"Fine-tuned perplexity: "

        f"{best_perplexity:.4f}"
    )

    print(

        f"Training time: "

        f"{format_duration(runtime)}"
    )

    print(f"Best checkpoint: {best_checkpoint}")

    print(f"Final model: {FINAL_MODEL_DIR}")

    print(f"Summary: {SUMMARY_PATH}")

    print("=" * 65)

    return summary


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(

        description="GPT-2 chatbot fine-tuning"
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(

        "--smoke",

        action="store_true",

        help="Run a small training smoke test"
    )

    group.add_argument(

        "--resume",

        action="store_true",

        help="Resume training from the last checkpoint"
    )

    arguments = parser.parse_args()

    if arguments.smoke:

        run_smoke_test()

    else:

        train_model(
            resume=arguments.resume
        )


if __name__ == "__main__":

    main()