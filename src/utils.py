"""Utility functions for the GPT-2 chatbot project."""

import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from src.config import DEVICE, SEED, USE_BF16, USE_FP16


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=SEED):
    """Initialize random number generators."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# DEVICE INFORMATION
# ============================================================

def get_device_info():
    """Collect computing device information."""

    info = {
        "pytorch_version": torch.__version__,
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "bf16_enabled": USE_BF16,
        "fp16_enabled": USE_FP16,
        "seed": SEED,
    }

    if DEVICE.type == "cuda":

        properties = torch.cuda.get_device_properties(0)

        info.update({
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_memory_gb": round(
                properties.total_memory / 1024**3, 2
            ),
            "compute_capability": list(
                torch.cuda.get_device_capability(0)
            ),
        })

    return info


def print_device_info():
    """Display computing device information."""

    info = get_device_info()

    print("=" * 65)
    print("COMPUTING DEVICE INFORMATION")
    print("=" * 65)

    print(f"PyTorch version: {info['pytorch_version']}")
    print(f"Selected device: {info['device']}")
    print(f"CUDA available: {info['cuda_available']}")
    print(f"CUDA version: {info['cuda_version']}")

    if info["cuda_available"]:
        print(f"GPU: {info['gpu_name']}")
        print(f"GPU memory: {info['gpu_memory_gb']} GB")
        print(f"Compute capability: {info['compute_capability']}")

    print(f"BF16 enabled: {info['bf16_enabled']}")
    print(f"FP16 enabled: {info['fp16_enabled']}")
    print(f"Random seed: {info['seed']}")

    print("=" * 65)


# ============================================================
# JSON OPERATIONS
# ============================================================

def save_json(data, path):
    """Save data to a JSON file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4
        )


def load_json(path):
    """Load data from a JSON file."""

    path = Path(path)

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# LANGUAGE MODEL METRICS
# ============================================================

def calculate_perplexity(loss):
    """Convert cross-entropy loss to perplexity."""

    loss = float(loss)

    if not math.isfinite(loss):
        return float("inf")

    try:
        return math.exp(loss)

    except OverflowError:
        return float("inf")


# ============================================================
# TIME FORMATTING
# ============================================================

def format_duration(seconds):
    """Convert seconds to HH:MM:SS."""

    seconds = int(seconds)

    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


# ============================================================
# GPU MEMORY
# ============================================================

def get_gpu_memory():
    """Return current and peak CUDA memory consumption."""

    if DEVICE.type != "cuda":

        return {
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "peak_allocated_mb": 0.0,
        }

    return {
        "allocated_mb": round(
            torch.cuda.memory_allocated() / 1024**2, 2
        ),
        "reserved_mb": round(
            torch.cuda.memory_reserved() / 1024**2, 2
        ),
        "peak_allocated_mb": round(
            torch.cuda.max_memory_allocated() / 1024**2, 2
        ),
    }


# ============================================================
# MODULE TESTS
# ============================================================

def run_tests():

    print("\nRUNNING UTILITY TESTS")
    print("-" * 65)

    # Random seed test

    set_seed(SEED)

    random_value_1 = random.random()
    numpy_value_1 = np.random.rand()
    tensor_1 = torch.rand(5)

    set_seed(SEED)

    assert random_value_1 == random.random()
    assert numpy_value_1 == np.random.rand()
    assert torch.equal(tensor_1, torch.rand(5))

    print("SEED REPRODUCIBILITY TEST: OK")

    # Device computation test

    x = torch.randn(1024, 1024, device=DEVICE)
    y = x @ x

    assert y.shape == (1024, 1024)
    assert torch.isfinite(y).all().item()

    print("DEVICE COMPUTATION TEST: OK")

    # Mixed precision test

    if DEVICE.type == "cuda":

        precision = (
            torch.bfloat16 if USE_BF16
            else torch.float16
        )

        with torch.autocast(
            device_type="cuda",
            dtype=precision
        ):
            result = x @ x

        assert torch.isfinite(result).all().item()
        assert result.dtype == precision

        print(f"Mixed precision dtype: {result.dtype}")
        print("MIXED PRECISION TEST: OK")

    # Perplexity calculation test

    assert calculate_perplexity(0.0) == 1.0

    assert math.isclose(
        calculate_perplexity(math.log(10)),
        10.0
    )

    print("PERPLEXITY TEST: OK")

    # Time formatting test

    assert format_duration(3661) == "01:01:01"

    print("TIME FORMATTING TEST: OK")

    # JSON test

    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:

        path = Path(directory) / "test.json"

        sample = {
            "model": "GPT-2",
            "seed": SEED,
            "status": "OK"
        }

        save_json(sample, path)

        assert load_json(path) == sample

    print("JSON OPERATIONS TEST: OK")

    print("-" * 65)

    print("GPU memory:")
    print(get_gpu_memory())

    print("=" * 65)
    print("ALL UTILITY TESTS PASSED")
    print("UTILS MODULE COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":

    set_seed()
    print_device_info()
    run_tests()