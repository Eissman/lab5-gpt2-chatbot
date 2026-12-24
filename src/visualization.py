"""Visualization of GPT-2 training and evaluation results."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

from PIL import Image

from src.config import RESULTS_DIR

from src.utils import load_json


# ============================================================
# VISUALIZATION SETTINGS
# ============================================================

COLORS = {

    "baseline": "#64748B",

    "finetuned": "#16A34A",

    "train": "#2563EB",

    "validation": "#EA580C",

    "test": "#7C3AED",
}

plt.rcParams.update({

    "font.size": 11,

    "axes.titlesize": 13,

    "axes.labelsize": 11,

    "figure.titlesize": 15,

    "axes.spines.top": False,

    "axes.spines.right": False,

    "figure.facecolor": "white",
})


# ============================================================
# FIGURE SAVING
# ============================================================

def save_figure(figure, filename):

    RESULTS_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    path = RESULTS_DIR / filename

    figure.savefig(

        path,

        dpi=180,

        bbox_inches="tight"
    )

    plt.close(figure)

    print(f"Saved: {path}")

    return path


# ============================================================
# DATASET DISTRIBUTION
# ============================================================

def plot_dataset_distribution():

    statistics = load_json(

        RESULTS_DIR / "dataset_statistics.json"
    )

    token_statistics = load_json(

        RESULTS_DIR / "tokenization_statistics.json"
    )

    splits = [

        "train",

        "validation",

        "test",
    ]

    names = [

        "Training",

        "Validation",

        "Test",
    ]

    counts = [

        statistics["splits"][name]["pairs"]

        for name in splits
    ]

    lengths = [

        token_statistics[name]["mean_length"]

        for name in splits
    ]

    colors = [

        COLORS["train"],

        COLORS["validation"],

        COLORS["test"],
    ]

    figure, axes = plt.subplots(

        1, 2,

        figsize=(12, 5)
    )

    axes[0].pie(

        counts,

        labels=names,

        autopct="%1.1f%%",

        colors=colors,

        startangle=90,

        wedgeprops={

            "edgecolor": "white",

            "linewidth": 2
        }
    )

    axes[0].set_title(

        f"Dialogue pairs: {sum(counts):,}"
    )

    bars = axes[1].bar(

        names,

        lengths,

        color=colors,

        width=0.6
    )

    axes[1].bar_label(

        bars,

        fmt="%.2f",

        padding=4
    )

    axes[1].set_title(

        "Average sequence length"
    )

    axes[1].set_ylabel(

        "Tokens per sequence"
    )

    axes[1].set_ylim(

        0,

        max(lengths) * 1.2
    )

    axes[1].grid(

        axis="y",

        alpha=0.2
    )

    figure.suptitle(

        "Cornell Movie Dialogs Corpus"
    )

    figure.tight_layout()

    return save_figure(

        figure,

        "dataset_distribution.png"
    )


# ============================================================
# TRAINING CURVES
# ============================================================

def plot_training_curves():

    history = pd.read_csv(

        RESULTS_DIR / "training_history.csv"
    )

    baseline = load_json(

        RESULTS_DIR / "pretrained_validation.json"
    )

    train = history.dropna(

        subset=["train_loss"]
    ).sort_values("step")

    validation = history.dropna(

        subset=["validation_loss"]
    ).sort_values("step")

    best = validation.loc[

        validation["validation_loss"].idxmin()
    ]

    figure, axes = plt.subplots(

        1, 2,

        figsize=(14, 5)
    )

    # Training and validation loss

    axes[0].plot(

        train["epoch"],

        train["train_loss"],

        color=COLORS["train"],

        alpha=0.25,

        linewidth=1,

        label="Training loss (raw)"
    )

    smoothed_loss = train[

        "train_loss"

    ].rolling(

        window=10,

        min_periods=1
    ).mean()

    axes[0].plot(

        train["epoch"],

        smoothed_loss,

        color=COLORS["train"],

        linewidth=2,

        label="Training loss (smoothed)"
    )

    val_epochs = np.concatenate((

        [0.0],

        validation["epoch"].to_numpy()
    ))

    val_losses = np.concatenate((

        [baseline["validation_loss"]],

        validation["validation_loss"].to_numpy()
    ))

    axes[0].plot(

        val_epochs,

        val_losses,

        marker="o",

        linewidth=2,

        color=COLORS["validation"],

        label="Validation loss"
    )

    axes[0].scatter(

        best["epoch"],

        best["validation_loss"],

        color=COLORS["finetuned"],

        marker="*",

        s=180,

        zorder=5,

        label="Best checkpoint"
    )

    axes[0].set_title(

        "Training and validation loss"
    )

    axes[0].set_xlabel("Epoch")

    axes[0].set_ylabel("Cross-entropy loss")

    axes[0].legend(fontsize=9)

    axes[0].grid(alpha=0.25)

    # Validation perplexity

    perplexities = np.concatenate((

        [baseline["validation_perplexity"]],

        validation[

            "validation_perplexity"

        ].to_numpy()
    ))

    axes[1].plot(

        val_epochs,

        perplexities,

        marker="o",

        linewidth=2,

        color=COLORS["finetuned"]
    )

    for epoch, perplexity in zip(

        val_epochs,

        perplexities
    ):

        axes[1].annotate(

            f"{perplexity:.2f}",

            (epoch, perplexity),

            xytext=(0, 9),

            textcoords="offset points",

            ha="center"
        )

    axes[1].set_title(

        "Validation perplexity"
    )

    axes[1].set_xlabel("Epoch")

    axes[1].set_ylabel("Perplexity")

    axes[1].set_ylim(

        0,

        max(perplexities) * 1.2
    )

    axes[1].grid(alpha=0.25)

    figure.suptitle(

        "GPT-2 fine-tuning history"
    )

    figure.tight_layout()

    return save_figure(

        figure,

        "training_curves.png"
    )


# ============================================================
# LEARNING RATE SCHEDULER
# ============================================================

def plot_learning_rate():

    history = pd.read_csv(

        RESULTS_DIR / "training_history.csv"
    )

    history = history.dropna(

        subset=["learning_rate"]
    ).sort_values("step")

    figure, axes = plt.subplots(

        figsize=(10, 5)
    )

    axes.plot(

        history["step"],

        history["learning_rate"],

        color=COLORS["train"],

        linewidth=2
    )

    axes.fill_between(

        history["step"],

        history["learning_rate"],

        alpha=0.1,

        color=COLORS["train"]
    )

    axes.set_title(

        "Linear learning rate schedule with warmup"
    )

    axes.set_xlabel("Optimizer step")

    axes.set_ylabel("Learning rate")

    axes.ticklabel_format(

        axis="y",

        style="sci",

        scilimits=(0, 0)
    )

    axes.grid(alpha=0.25)

    figure.tight_layout()

    return save_figure(

        figure,

        "learning_rate.png"
    )


# ============================================================
# COMPARISON BAR CHART
# ============================================================

def plot_metric_pair(

    axes,

    values,

    title,

    ylabel,

    label_format="%.2f",

    upper_limit=None
):

    names = [

        "Pretrained",

        "Fine-tuned",
    ]

    bars = axes.bar(

        names,

        values,

        color=[

            COLORS["baseline"],

            COLORS["finetuned"]
        ],

        width=0.6
    )

    axes.bar_label(

        bars,

        fmt=label_format,

        padding=5
    )

    axes.set_title(title)

    axes.set_ylabel(ylabel)

    axes.set_ylim(

        0,

        upper_limit

        if upper_limit is not None

        else max(values) * 1.2 + 0.01
    )

    axes.grid(

        axis="y",

        alpha=0.2
    )


# ============================================================
# INDEPENDENT TEST COMPARISON
# ============================================================

def plot_test_comparison():

    comparison = load_json(

        RESULTS_DIR / "test_comparison.json"
    )

    baseline = comparison["baseline"]

    finetuned = comparison["finetuned"]

    figure, axes = plt.subplots(

        1, 3,

        figsize=(14, 5)
    )

    plot_metric_pair(

        axes[0],

        [

            baseline["test_loss"],

            finetuned["test_loss"]
        ],

        "Test loss",

        "Loss",

        label_format="%.4f"
    )

    plot_metric_pair(

        axes[1],

        [

            baseline["perplexity"],

            finetuned["perplexity"]
        ],

        "Test perplexity",

        "Perplexity"
    )

    plot_metric_pair(

        axes[2],

        [

            baseline["token_accuracy"],

            finetuned["token_accuracy"]
        ],

        "Next-token accuracy",

        "Accuracy (%)",

        upper_limit=100
    )

    figure.suptitle(

        "GPT-2 independent test comparison"
    )

    figure.tight_layout()

    return save_figure(

        figure,

        "test_metrics_comparison.png"
    )


# ============================================================
# GENERATION COMPARISON
# ============================================================

def plot_generation_comparison():

    dataframe = pd.read_csv(

        RESULTS_DIR / "response_comparison.csv"
    )

    pretrained_length = dataframe[

        "pretrained_tokens"

    ].mean()

    finetuned_length = dataframe[

        "finetuned_tokens"

    ].mean()

    pretrained_eos = (

        dataframe["pretrained_ended_with_eos"]

        .astype(str)

        .str.lower()

        .eq("true")

        .mean() * 100
    )

    finetuned_eos = (

        dataframe["finetuned_ended_with_eos"]

        .astype(str)

        .str.lower()

        .eq("true")

        .mean() * 100
    )

    figure, axes = plt.subplots(

        1, 2,

        figsize=(10, 5)
    )

    plot_metric_pair(

        axes[0],

        [

            pretrained_length,

            finetuned_length
        ],

        "Average generated length",

        "Tokens"
    )

    plot_metric_pair(

        axes[1],

        [

            pretrained_eos,

            finetuned_eos
        ],

        "End-of-sequence rate",

        "EOS rate (%)",

        label_format="%.1f",

        upper_limit=115
    )

    axes[1].set_yticks(

        [0, 20, 40, 60, 80, 100]
    )

    figure.suptitle(

        f"Response generation comparison "

        f"({len(dataframe)} questions)"
    )

    figure.tight_layout()

    return save_figure(

        figure,

        "generation_comparison.png"
    )


# ============================================================
# OUTPUT FILE VALIDATION
# ============================================================

def validate_figures(paths):

    print("\n" + "-" * 65)

    print("VISUALIZATION FILE VALIDATION")

    print("-" * 65)

    total_size = 0

    for path in paths:

        assert path.exists()

        assert path.stat().st_size > 0

        with Image.open(path) as image:

            assert image.format == "PNG"

            image.verify()

        size = path.stat().st_size / 1024

        total_size += size

        print(

            f"{path.name}: "

            f"{size:.2f} KB - OK"
        )

    print("-" * 65)

    print(f"Generated figures: {len(paths)}")

    print(f"Total size: {total_size:.2f} KB")

    print("ALL FIGURES VERIFIED")


# ============================================================
# MAIN VISUALIZATION PIPELINE
# ============================================================

def generate_all_figures():

    print("=" * 65)

    print("GPT-2 RESULTS VISUALIZATION")

    print("=" * 65)

    paths = []

    print("\n[1/5] Dataset visualization...")

    paths.append(

        plot_dataset_distribution()
    )

    print("\n[2/5] Training curves...")

    paths.append(

        plot_training_curves()
    )

    print("\n[3/5] Learning rate schedule...")

    paths.append(

        plot_learning_rate()
    )

    print("\n[4/5] Test metrics comparison...")

    paths.append(

        plot_test_comparison()
    )

    print("\n[5/5] Generation comparison...")

    paths.append(

        plot_generation_comparison()
    )

    validate_figures(paths)

    print("=" * 65)

    print("VISUALIZATION COMPLETED SUCCESSFULLY")

    print("=" * 65)

    return paths


if __name__ == "__main__":

    generate_all_figures()