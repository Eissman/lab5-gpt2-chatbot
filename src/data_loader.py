"""Cornell Movie Dialogs Corpus loading and preparation."""

import ast
import html
import json
import random
import re
import shutil
import zipfile

import requests

from pathlib import Path
from tqdm import tqdm

from src.config import (
    CORPUS_URL,
    RAW_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
    TRAIN_RATIO,
    VAL_RATIO,
    SEED,
    create_directories,
)

from src.utils import save_json


# ============================================================
# CORPUS FILES
# ============================================================

ARCHIVE_PATH = RAW_DIR / "cornell_movie_dialogs_corpus.zip"

LINES_PATH = RAW_DIR / "movie_lines.txt"
CONVERSATIONS_PATH = RAW_DIR / "movie_conversations.txt"

DELIMITER = " +++$+++ "

SPLIT_NAMES = ("train", "validation", "test")


# ============================================================
# CORPUS DOWNLOADING
# ============================================================

def download_corpus():
    """Download the original corpus archive."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if ARCHIVE_PATH.exists():

        print(f"Archive already exists: {ARCHIVE_PATH.name}")

        if not zipfile.is_zipfile(ARCHIVE_PATH):
            raise ValueError("Existing corpus archive is invalid.")

        return ARCHIVE_PATH

    print("Downloading Cornell Movie Dialogs Corpus...")

    temporary_path = ARCHIVE_PATH.with_suffix(".part")

    with requests.get(
        CORPUS_URL,
        stream=True,
        timeout=(30, 120)
    ) as response:

        response.raise_for_status()

        total_size = int(
            response.headers.get("content-length", 0)
        )

        with temporary_path.open("wb") as file:

            with tqdm(
                total=total_size or None,
                unit="B",
                unit_scale=True,
                desc="Downloading"
            ) as progress:

                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):

                    if chunk:
                        file.write(chunk)
                        progress.update(len(chunk))

    if not zipfile.is_zipfile(temporary_path):
        raise ValueError("Downloaded file is not a ZIP archive.")

    temporary_path.replace(ARCHIVE_PATH)

    print(f"Saved: {ARCHIVE_PATH}")

    return ARCHIVE_PATH


# ============================================================
# CORPUS EXTRACTION
# ============================================================

def extract_corpus():
    """Extract only the two required corpus files."""

    if LINES_PATH.exists() and CONVERSATIONS_PATH.exists():

        print("Corpus files already extracted.")

        return

    archive_path = download_corpus()

    required_files = {
        "movie_lines.txt": LINES_PATH,
        "movie_conversations.txt": CONVERSATIONS_PATH,
    }

    with zipfile.ZipFile(archive_path, "r") as archive:

        for filename, destination in required_files.items():

            matches = [
                member
                for member in archive.namelist()
                if Path(member).name == filename
            ]

            if len(matches) != 1:
                raise FileNotFoundError(
                    f"Required corpus file not found: {filename}"
                )

            temporary_path = destination.with_suffix(".part")

            with archive.open(matches[0]) as source:

                with temporary_path.open("wb") as target:
                    shutil.copyfileobj(source, target)

            temporary_path.replace(destination)

            print(f"Extracted: {destination.name}")


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):
    """Clean dialogue text without removing punctuation."""

    text = html.unescape(text)

    text = re.sub(
        r"</?(?:i|u|b)>",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# MOVIE LINE PARSING
# ============================================================

def load_movie_lines():
    """Load dialogue lines indexed by line identifier."""

    movie_lines = {}

    skipped_lines = 0

    with LINES_PATH.open(
        "r",
        encoding="iso-8859-1"
    ) as file:

        for line in file:

            parts = line.rstrip("\r\n").split(
                DELIMITER,
                maxsplit=4
            )

            if len(parts) != 5:

                skipped_lines += 1
                continue

            line_id = parts[0]
            movie_id = parts[2]
            text = clean_text(parts[4])

            if text:

                movie_lines[line_id] = {
                    "movie_id": movie_id,
                    "text": text,
                }

    print(f"Loaded movie lines: {len(movie_lines):,}")
    print(f"Malformed movie lines: {skipped_lines:,}")

    return movie_lines


# ============================================================
# DIALOGUE PAIR EXTRACTION
# ============================================================

def build_dialogue_pairs(movie_lines):
    """Build adjacent question-answer dialogue pairs."""

    pairs = []

    conversation_count = 0
    skipped_conversations = 0

    with CONVERSATIONS_PATH.open(
        "r",
        encoding="iso-8859-1"
    ) as file:

        for conversation_id, line in enumerate(file):

            parts = line.rstrip("\r\n").split(
                DELIMITER,
                maxsplit=3
            )

            if len(parts) != 4:

                skipped_conversations += 1
                continue

            movie_id = parts[2]

            try:
                line_ids = ast.literal_eval(parts[3])

            except (ValueError, SyntaxError):

                skipped_conversations += 1
                continue

            if not isinstance(line_ids, list):

                skipped_conversations += 1
                continue

            if not all(
                isinstance(item, str)
                for item in line_ids
            ):

                skipped_conversations += 1
                continue

            conversation_count += 1

            for input_id, target_id in zip(
                line_ids,
                line_ids[1:]
            ):

                if (
                    input_id not in movie_lines
                    or target_id not in movie_lines
                ):
                    continue

                input_line = movie_lines[input_id]
                target_line = movie_lines[target_id]

                if (
                    input_line["movie_id"] != movie_id
                    or target_line["movie_id"] != movie_id
                ):
                    continue

                question = input_line["text"]
                answer = target_line["text"]

                if not question or not answer:
                    continue

                pairs.append({
                    "movie_id": movie_id,
                    "conversation_id": conversation_id,
                    "input_id": input_id,
                    "target_id": target_id,
                    "input": question,
                    "target": answer,
                })

    print(f"Conversations: {conversation_count:,}")

    print(
        f"Skipped conversations: "
        f"{skipped_conversations:,}"
    )

    print(f"Dialogue pairs: {len(pairs):,}")

    return pairs


# ============================================================
# MOVIE-BASED DATASET SPLITTING
# ============================================================

def split_dialogue_pairs(pairs):
    """Split dialogue pairs by movie identifiers."""

    movie_ids = sorted({
        pair["movie_id"]
        for pair in pairs
    })

    if len(movie_ids) < 10:
        raise ValueError("Not enough movies for dataset splitting.")

    generator = random.Random(SEED)
    generator.shuffle(movie_ids)

    movie_count = len(movie_ids)

    train_end = int(movie_count * TRAIN_RATIO)

    val_end = train_end + int(movie_count * VAL_RATIO)

    train_movies = set(movie_ids[:train_end])

    val_movies = set(
        movie_ids[train_end:val_end]
    )

    test_movies = set(movie_ids[val_end:])

    movie_to_split = {}

    for split_name, movies in (
        ("train", train_movies),
        ("validation", val_movies),
        ("test", test_movies),
    ):

        for movie_id in movies:
            movie_to_split[movie_id] = split_name

    splits = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for pair in pairs:

        split_name = movie_to_split[
            pair["movie_id"]
        ]

        splits[split_name].append(pair)

    return splits


# ============================================================
# SPLIT VALIDATION
# ============================================================

def validate_splits(splits, expected_total=None):
    """Check split size and movie-level independence."""

    for split_name in SPLIT_NAMES:

        assert len(splits[split_name]) > 0

        for pair in splits[split_name]:

            assert pair["input"].strip()
            assert pair["target"].strip()
            assert pair["movie_id"]

    movie_sets = {
        split_name: {
            pair["movie_id"]
            for pair in splits[split_name]
        }

        for split_name in SPLIT_NAMES
    }

    assert movie_sets["train"].isdisjoint(
        movie_sets["validation"]
    )

    assert movie_sets["train"].isdisjoint(
        movie_sets["test"]
    )

    assert movie_sets["validation"].isdisjoint(
        movie_sets["test"]
    )

    total = sum(
        len(rows)
        for rows in splits.values()
    )

    if expected_total is not None:
        assert total == expected_total

    print("DATASET CONTENT TEST: OK")
    print("DATASET SIZE TEST: OK")
    print("MOVIE SPLIT INDEPENDENCE TEST: OK")


# ============================================================
# JSONL OPERATIONS
# ============================================================

def save_splits(splits):
    """Save all dataset splits in JSONL format."""

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for split_name, rows in splits.items():

        path = PROCESSED_DIR / f"{split_name}.jsonl"

        with path.open(
            "w",
            encoding="utf-8"
        ) as file:

            for row in rows:

                file.write(
                    json.dumps(
                        row,
                        ensure_ascii=False
                    ) + "\n"
                )

        print(f"Saved: {path}")


def load_splits():
    """Load previously prepared dataset splits."""

    splits = {}

    for split_name in SPLIT_NAMES:

        path = PROCESSED_DIR / f"{split_name}.jsonl"

        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing. Run src.data_loader first."
            )

        with path.open(
            "r",
            encoding="utf-8"
        ) as file:

            splits[split_name] = [
                json.loads(line)

                for line in file
                if line.strip()
            ]

    return splits


# ============================================================
# DATASET STATISTICS
# ============================================================

def generate_statistics(splits):
    """Calculate descriptive dataset statistics."""

    statistics = {
        "seed": SEED,
        "split_method": "movie_id",
        "total_pairs": sum(
            len(rows)
            for rows in splits.values()
        ),
        "total_movies": len({
            pair["movie_id"]

            for rows in splits.values()
            for pair in rows
        }),
        "splits": {},
    }

    for split_name, rows in splits.items():

        movie_count = len({
            pair["movie_id"]
            for pair in rows
        })

        mean_input_words = sum(
            len(pair["input"].split())
            for pair in rows
        ) / len(rows)

        mean_target_words = sum(
            len(pair["target"].split())
            for pair in rows
        ) / len(rows)

        statistics["splits"][split_name] = {
            "pairs": len(rows),
            "movies": movie_count,
            "mean_input_words": round(
                mean_input_words, 2
            ),
            "mean_target_words": round(
                mean_target_words, 2
            ),
        }

    save_json(
        statistics,
        RESULTS_DIR / "dataset_statistics.json"
    )

    return statistics


def print_statistics(statistics):

    print("\n" + "=" * 65)
    print("DATASET STATISTICS")
    print("=" * 65)

    print(
        f"Total movie IDs: "
        f"{statistics['total_movies']:,}"
    )

    print(
        f"Total dialogue pairs: "
        f"{statistics['total_pairs']:,}"
    )

    print("-" * 65)

    print(
        f"{'Split':<15}"
        f"{'Movies':>10}"
        f"{'Pairs':>15}"
    )

    print("-" * 65)

    for name, values in statistics["splits"].items():

        print(
            f"{name:<15}"
            f"{values['movies']:>10,}"
            f"{values['pairs']:>15,}"
        )

    print("-" * 65)

    for name, values in statistics["splits"].items():

        print(f"\n{name.upper()}")

        print(
            f"Average input length: "
            f"{values['mean_input_words']} words"
        )

        print(
            f"Average answer length: "
            f"{values['mean_target_words']} words"
        )


# ============================================================
# MAIN DATASET PIPELINE
# ============================================================

def prepare_dataset():

    create_directories()

    print("=" * 65)
    print("CORNELL MOVIE DIALOGS CORPUS")
    print("=" * 65)

    extract_corpus()

    print("\nParsing movie lines...")

    movie_lines = load_movie_lines()

    print("\nBuilding dialogue pairs...")

    pairs = build_dialogue_pairs(movie_lines)

    print("\nSplitting dataset by movies...")

    splits = split_dialogue_pairs(pairs)

    validate_splits(
        splits,
        expected_total=len(pairs)
    )

    repeated_splits = split_dialogue_pairs(pairs)

    assert splits == repeated_splits

    print("SPLIT REPRODUCIBILITY TEST: OK")

    print("\nSaving processed dataset...")

    save_splits(splits)

    restored = load_splits()

    assert restored == splits

    print("DATASET SAVE AND LOAD TEST: OK")

    statistics = generate_statistics(splits)

    print_statistics(statistics)

    print("\n" + "=" * 65)
    print("ALL DATASET TESTS PASSED")
    print("DATASET PREPARATION COMPLETED SUCCESSFULLY")
    print("=" * 65)

    return splits


if __name__ == "__main__":

    prepare_dataset()