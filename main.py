"""Main entry point for Laboratory Work No. 5."""

import argparse
import csv
import json
import math
import subprocess
import sys

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent

RESULTS_DIR = ROOT_DIR / "results"


# ============================================================
# SAVED RESULTS
# ============================================================

def read_report(filename):

    path = RESULTS_DIR / filename

    with path.open(

        "r",

        encoding="utf-8"

    ) as file:

        return json.load(file)


def read_csv(filename):

    path = RESULTS_DIR / filename

    with path.open(

        "r",

        encoding="utf-8-sig",

        newline=""

    ) as file:

        return list(csv.DictReader(file))


# ============================================================
# RESULTS VALIDATION
# ============================================================

def verify_saved_results():

    required_files = [

        "dataset_statistics.json",

        "tokenization_statistics.json",

        "pretrained_validation.json",

        "training_summary.json",

        "training_history.csv",

        "test_comparison.csv",

        "test_comparison.json",

        "response_comparison.csv",

        "dataset_distribution.png",

        "training_curves.png",

        "learning_rate.png",

        "test_metrics_comparison.png",

        "generation_comparison.png",
    ]

    print("=" * 65)

    print("SAVED RESULTS VERIFICATION")

    print("=" * 65)

    for filename in required_files:

        path = RESULTS_DIR / filename

        if not path.is_file():

            raise FileNotFoundError(path)

        if path.stat().st_size == 0:

            raise ValueError(

                f"Empty result file: {filename}"
            )

        if path.suffix == ".png":

            with path.open("rb") as file:

                if file.read(8) != b"\x89PNG\r\n\x1a\n":

                    raise ValueError(

                        f"Invalid PNG file: {filename}"
                    )

        print(f"{filename}: OK")

    dataset = read_report(

        "dataset_statistics.json"
    )

    tokenization = read_report(

        "tokenization_statistics.json"
    )

    training = read_report(

        "training_summary.json"
    )

    evaluation = read_report(

        "test_comparison.json"
    )

    history = read_csv(

        "training_history.csv"
    )

    responses = read_csv(

        "response_comparison.csv"
    )

    metrics_csv = read_csv(

        "test_comparison.csv"
    )

    # Dataset consistency

    total_pairs = sum(

        item["pairs"]

        for item in dataset["splits"].values()
    )

    assert total_pairs == dataset["total_pairs"]

    for name in ("train", "validation", "test"):

        assert (

            dataset["splits"][name]["pairs"]

            == tokenization[name]["samples"]
        )

    print("DATASET CONSISTENCY TEST: OK")

    # Independent test consistency

    baseline = evaluation["baseline"]

    finetuned = evaluation["finetuned"]

    assert (

        baseline["test_samples"]

        == finetuned["test_samples"]

        == dataset["splits"]["test"]["pairs"]
    )

    assert (

        baseline["target_tokens"]

        == finetuned["target_tokens"]
    )

    # Language modeling metrics

    for metrics in (baseline, finetuned):

        assert math.isclose(

            math.exp(metrics["test_loss"]),

            metrics["perplexity"],

            rel_tol=1e-6
        )

        expected_accuracy = (

            metrics["correct_tokens"]

            / metrics["target_tokens"]

            * 100
        )

        assert math.isclose(

            expected_accuracy,

            metrics["token_accuracy"],

            rel_tol=1e-6
        )

    assert len(metrics_csv) == 2

    for row, metrics in zip(

        metrics_csv,

        (baseline, finetuned)
    ):

        assert row["model"] == metrics["model"]

        assert math.isclose(

            float(row["test_loss"]),

            metrics["test_loss"],

            rel_tol=1e-6
        )

    print("TEST METRICS CONSISTENCY TEST: OK")

    # Best validation result

    validation_history = [

        row

        for row in history

        if row.get("validation_loss")
    ]

    assert validation_history

    best_row = min(

        validation_history,

        key=lambda row: float(

            row["validation_loss"]
        )
    )

    assert math.isclose(

        float(best_row["validation_loss"]),

        training["finetuned_validation_loss"],

        rel_tol=1e-4
    )

    print("BEST MODEL RESULT TEST: OK")

    # Response comparison

    assert responses

    questions = [

        row["question"]

        for row in responses
    ]

    assert len(set(questions)) == len(questions)

    for row in responses:

        assert int(row["pretrained_tokens"]) > 0

        assert int(row["finetuned_tokens"]) > 0

    print("GENERATION RESULTS TEST: OK")

    print("=" * 65)

    print("ALL SAVED RESULTS VERIFIED")

    return {

        "dataset": dataset,

        "training": training,

        "evaluation": evaluation,

        "best_epoch": float(best_row["epoch"]),

        "questions": len(responses),

        "files": len(required_files),
    }


# ============================================================
# PROJECT SUMMARY
# ============================================================

def show_summary():

    print("=" * 65)

    print("LABORATORY WORK No. 5")

    print("GPT-2 CHATBOT DEVELOPMENT")

    print("=" * 65)

    print("Model: GPT-2")

    print("Dataset: Cornell Movie Dialogs Corpus")

    print("Framework: PyTorch and Hugging Face")

    print("Training method: Full Fine-Tuning")

    print("Optimizer: AdamW")

    print("=" * 65)

    reports = verify_saved_results()

    dataset = reports["dataset"]

    training = reports["training"]

    evaluation = reports["evaluation"]

    baseline = evaluation["baseline"]

    finetuned = evaluation["finetuned"]

    print("\n" + "=" * 65)

    print("DATASET INFORMATION")

    print("=" * 65)

    print(

        f"Movies: "

        f"{dataset['total_movies']:,}"
    )

    print(

        f"Dialogue pairs: "

        f"{dataset['total_pairs']:,}"
    )

    for name, values in (

        dataset["splits"].items()
    ):

        print(

            f"{name.capitalize()} samples: "

            f"{values['pairs']:,}"
        )

    print("\n" + "=" * 65)

    print("TRAINING RESULTS")

    print("=" * 65)

    print(

        f"Trainable parameters: "

        f"{training['trainable_parameters']:,}"
    )

    print(

        f"Completed epochs: "

        f"{training['completed_epoch']}"
    )

    print(

        f"Training steps: "

        f"{training['training_steps']:,}"
    )

    print(

        f"Best epoch: "

        f"{reports['best_epoch']:.0f}"
    )

    print(

        f"Best checkpoint: "

        f"{training['best_checkpoint']}"
    )

    print(

        f"Pretrained validation loss: "

        f"{training['pretrained_validation_loss']:.6f}"
    )

    print(

        f"Fine-tuned validation loss: "

        f"{training['finetuned_validation_loss']:.6f}"
    )

    print(

        f"Training time: "

        f"{training['training_runtime_seconds'] / 60:.2f} min"
    )

    print("\n" + "=" * 65)

    print("INDEPENDENT TEST RESULTS")

    print("=" * 65)

    print(

        f"{'Metric':<25}"

        f"{'Pretrained':>15}"

        f"{'Fine-tuned':>15}"
    )

    print("-" * 65)

    for key, label in [

        ("test_loss", "Test loss"),

        ("perplexity", "Perplexity"),

        ("token_accuracy", "Token accuracy (%)"),
    ]:

        print(

            f"{label:<25}"

            f"{baseline[key]:>15.4f}"

            f"{finetuned[key]:>15.4f}"
        )

    print("-" * 65)

    print(

        f"Test loss reduction: "

        f"{evaluation['loss_reduction_percent']:.2f}%"
    )

    print(

        f"Perplexity reduction: "

        f"{evaluation['perplexity_reduction_percent']:.2f}%"
    )

    print(

        f"Token accuracy gain: "

        f"{evaluation['token_accuracy_gain_pp']:+.2f} p.p."
    )

    print(

        f"Demonstration questions: "

        f"{reports['questions']}"
    )

    print(

        f"Verified result files: "

        f"{reports['files']}"
    )

    print("=" * 65)

    print("PROJECT VERIFICATION COMPLETED SUCCESSFULLY")

    print("=" * 65)


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(

        description="GPT-2 dialogue chatbot project"
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(

        "--prepare",

        action="store_true",

        help="Download and tokenize the dataset"
    )

    group.add_argument(

        "--smoke",

        action="store_true",

        help="Run training smoke test"
    )

    group.add_argument(

        "--train",

        action="store_true",

        help="Run full fine-tuning"
    )

    group.add_argument(

        "--resume",

        action="store_true",

        help="Resume training from checkpoint"
    )

    group.add_argument(

        "--evaluate",

        action="store_true",

        help="Evaluate models on the test dataset"
    )

    group.add_argument(

        "--compare",

        action="store_true",

        help="Compare generated responses"
    )

    group.add_argument(

        "--chat",

        action="store_true",

        help="Launch the interactive chatbot"
    )

    group.add_argument(

        "--visualize",

        action="store_true",

        help="Generate all result figures"
    )

    group.add_argument(

        "--test",

        action="store_true",

        help="Run automated tests"
    )

    parser.add_argument(

        "--pretrained",

        action="store_true",

        help="Use pretrained GPT-2 in chat mode"
    )

    parser.add_argument(

        "--greedy",

        action="store_true",

        help="Disable sampling during generation"
    )

    arguments = parser.parse_args()

    if arguments.pretrained and not arguments.chat:

        parser.error(

            "--pretrained requires --chat"
        )

    if arguments.greedy and not (

        arguments.chat or arguments.compare
    ):

        parser.error(

            "--greedy requires --chat or --compare"
        )

    if arguments.prepare:

        from src.data_loader import prepare_dataset

        from src.preprocessing import (

            prepare_tokenized_dataset
        )

        prepare_dataset()

        prepare_tokenized_dataset()

    elif arguments.smoke:

        from src.train import run_smoke_test

        run_smoke_test()

    elif arguments.train:

        from src.train import train_model

        train_model()

    elif arguments.resume:

        from src.train import train_model

        train_model(resume=True)

    elif arguments.evaluate:

        from src.evaluate import run_evaluation

        run_evaluation()

    elif arguments.compare:

        from src.inference import compare_models

        compare_models(

            do_sample=not arguments.greedy
        )

    elif arguments.chat:

        from src.inference import interactive_chat

        interactive_chat(

            pretrained=arguments.pretrained,

            do_sample=not arguments.greedy
        )

    elif arguments.visualize:

        from src.visualization import (

            generate_all_figures
        )

        generate_all_figures()

    elif arguments.test:

        return subprocess.call(

            [

                sys.executable,

                "-m",

                "pytest",

                "-v",

                str(ROOT_DIR / "tests")
            ],

            cwd=ROOT_DIR
        )

    else:

        show_summary()

    return 0


if __name__ == "__main__":

    sys.exit(main())