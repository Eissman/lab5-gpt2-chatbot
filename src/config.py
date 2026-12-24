"""Central configuration for the GPT-2 chatbot project."""

from pathlib import Path

import torch


# ============================================================
# PROJECT INFORMATION
# ============================================================

PROJECT_NAME = "GPT2_Chatbot"
LAB_NUMBER = 5

SEED = 42
MODEL_NAME = "gpt2"
DATASET_NAME = "Cornell Movie Dialogs Corpus"


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

MODEL_DIR = ROOT_DIR / "models"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
LOG_DIR = ROOT_DIR / "logs"

FINAL_MODEL_DIR = MODEL_DIR / "gpt2-dialogue-finetuned"


# ============================================================
# DATASET CONFIGURATION
# ============================================================

CORPUS_URL = (
    "https://www.cs.cornell.edu/~cristian/data/"
    "cornell_movie_dialogs_corpus.zip"
)

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

MAX_LENGTH = 128


# ============================================================
# COMPUTING DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_BF16 = (
    DEVICE.type == "cuda"
    and torch.cuda.is_bf16_supported()
)

USE_FP16 = DEVICE.type == "cuda" and not USE_BF16


# ============================================================
# TRAINING HYPERPARAMETERS
# ============================================================

EPOCHS = 3

TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 16

GRADIENT_ACCUMULATION_STEPS = 2

EFFECTIVE_BATCH_SIZE = (
    TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
)

LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01

ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPSILON = 1e-8

WARMUP_RATIO = 0.05
MAX_GRAD_NORM = 1.0

LOGGING_STEPS = 50
SAVE_TOTAL_LIMIT = 2

NUM_WORKERS = 0


# ============================================================
# TEXT GENERATION PARAMETERS
# ============================================================

MAX_NEW_TOKENS = 48

TEMPERATURE = 0.8
TOP_K = 50
TOP_P = 0.95

REPETITION_PENALTY = 1.15

DO_SAMPLE = True


# ============================================================
# DIRECTORY INITIALIZATION
# ============================================================

def create_directories():
    """Create all required project directories."""

    directories = [
        DATA_DIR,
        RAW_DIR,
        PROCESSED_DIR,
        MODEL_DIR,
        CHECKPOINT_DIR,
        RESULTS_DIR,
        LOG_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

def validate_config():
    """Validate project configuration."""

    assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-8

    assert TRAIN_BATCH_SIZE > 0
    assert EVAL_BATCH_SIZE > 0
    assert GRADIENT_ACCUMULATION_STEPS > 0

    assert EPOCHS > 0
    assert LEARNING_RATE > 0

    assert MAX_LENGTH <= 1024
    assert MAX_NEW_TOKENS > 0

    assert 0 < TOP_P <= 1
    assert TEMPERATURE > 0

    assert not (USE_FP16 and USE_BF16)

    print("CONFIGURATION TEST: OK")


# ============================================================
# CONFIGURATION DISPLAY
# ============================================================

def print_config():

    print("=" * 65)
    print("LABORATORY WORK No. 5")
    print("GPT-2 CHATBOT DEVELOPMENT")
    print("=" * 65)

    print(f"Project: {PROJECT_NAME}")
    print(f"Model: {MODEL_NAME}")
    print(f"Dataset: {DATASET_NAME}")
    print(f"Device: {DEVICE}")
    print(f"Random seed: {SEED}")

    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

        memory = (
            torch.cuda.get_device_properties(0).total_memory
            / 1024**3
        )

        print(f"GPU memory: {memory:.2f} GB")

    print("-" * 65)

    print(f"Training ratio: {TRAIN_RATIO:.0%}")
    print(f"Validation ratio: {VAL_RATIO:.0%}")
    print(f"Test ratio: {TEST_RATIO:.0%}")
    print(f"Maximum sequence length: {MAX_LENGTH}")

    print("-" * 65)

    print(f"Epochs: {EPOCHS}")
    print(f"Training batch size: {TRAIN_BATCH_SIZE}")
    print(f"Evaluation batch size: {EVAL_BATCH_SIZE}")

    print(
        f"Gradient accumulation: "
        f"{GRADIENT_ACCUMULATION_STEPS}"
    )

    print(f"Effective batch size: {EFFECTIVE_BATCH_SIZE}")

    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Weight decay: {WEIGHT_DECAY}")
    print("Optimizer: AdamW")

    print(f"BF16 enabled: {USE_BF16}")
    print(f"FP16 enabled: {USE_FP16}")

    print("-" * 65)

    print(f"Maximum new tokens: {MAX_NEW_TOKENS}")
    print(f"Temperature: {TEMPERATURE}")
    print(f"Top-k: {TOP_K}")
    print(f"Top-p: {TOP_P}")
    print(f"Repetition penalty: {REPETITION_PENALTY}")

    print("=" * 65)


if __name__ == "__main__":
    create_directories()
    validate_config()
    print_config()