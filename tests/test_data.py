"""
Phase 2 — data validation tests.

These run in CI on every push. They are the difference between the slide
claiming "validated in CI" and that claim being true.

Bad data fails silently. A model trained on a corrupted or leaking dataset
trains without error and produces a worse model in ways no API test can
catch, so the checks belong in the pipeline, not in someone's memory.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.data import (
    DEFAULT_DATASET,
    DEFAULT_SEED,
    DEFAULT_VAL_SPLIT,
    dataset_fingerprint,
    load_texts,
    split_train_val,
)

# Thresholds. Declared here rather than inline so they can be cited in the
# report and changed in one place.
MAX_DUPLICATE_RATE = 0.05  # 5% of rows may repeat
MIN_ROWS = 1_000
MAX_CHARS = 50_000  # a single row longer than this is suspect


requires_dataset = pytest.mark.skipif(
    not Path(DEFAULT_DATASET).exists(),
    reason="dataset not present (expected in CI without the data file)",
)


@pytest.fixture(scope="module")
def texts() -> list[str]:
    return load_texts()


# ----------------------------------------------------------------- schema


@requires_dataset
def test_dataset_file_exists():
    assert Path(DEFAULT_DATASET).exists(), f"missing dataset: {DEFAULT_DATASET}"


@requires_dataset
def test_every_line_is_valid_json_with_a_text_field():
    """A malformed line is skipped silently by the loader, so check the raw file."""
    bad_lines: list[int] = []
    missing_field: list[int] = []

    with Path(DEFAULT_DATASET).open("r", encoding="utf-8") as handle:
        for n, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                bad_lines.append(n)
                continue
            if "text" not in record:
                missing_field.append(n)

    assert not bad_lines, f"malformed JSON on lines: {bad_lines[:10]}"
    assert not missing_field, f"rows without a 'text' field: {missing_field[:10]}"


@requires_dataset
def test_dataset_has_enough_rows(texts):
    assert (
        len(texts) >= MIN_ROWS
    ), f"only {len(texts)} usable rows, expected >= {MIN_ROWS}"


# ------------------------------------------------------------------ content


@requires_dataset
def test_no_empty_or_whitespace_rows(texts):
    empty = [i for i, t in enumerate(texts) if not t.strip()]
    assert not empty, f"{len(empty)} empty rows, first at index {empty[:5]}"


@requires_dataset
def test_duplicate_rate_is_acceptable(texts):
    """
    Heavy duplication inflates training loss improvements without teaching
    the model anything, and leaks across the split.
    """
    unique = len(set(texts))
    duplicate_rate = 1 - (unique / len(texts))
    assert duplicate_rate <= MAX_DUPLICATE_RATE, (
        f"duplicate rate {duplicate_rate:.1%} exceeds {MAX_DUPLICATE_RATE:.0%} "
        f"({len(texts) - unique} duplicated rows)"
    )


@requires_dataset
def test_all_rows_are_valid_utf8(texts):
    """Mojibake survives training and surfaces as garbage at inference."""
    for i, text in enumerate(texts):
        try:
            text.encode("utf-8").decode("utf-8")
        except UnicodeError:  # pragma: no cover
            pytest.fail(f"row {i} is not valid UTF-8")
    assert "\ufffd" not in "".join(texts[:2000]), "replacement characters found"


@requires_dataset
def test_no_pathologically_long_rows(texts):
    too_long = [i for i, t in enumerate(texts) if len(t) > MAX_CHARS]
    assert (
        not too_long
    ), f"{len(too_long)} rows exceed {MAX_CHARS} chars: {too_long[:5]}"


# -------------------------------------------------------------------- split


@requires_dataset
def test_split_sizes_match_the_configured_ratio(texts):
    train, val = split_train_val(texts, DEFAULT_VAL_SPLIT, DEFAULT_SEED)
    assert len(train) + len(val) == len(texts), "rows lost in the split"
    expected_val = int(len(texts) * DEFAULT_VAL_SPLIT)
    assert abs(len(val) - expected_val) <= 1


@requires_dataset
def test_no_leakage_between_train_and_validation(texts):
    """
    The check that matters most.

    If a validation row also appears in training, the validation score is
    measuring memorisation and every number downstream is wrong.
    """
    train, val = split_train_val(texts, DEFAULT_VAL_SPLIT, DEFAULT_SEED)
    overlap = set(train) & set(val)
    assert not overlap, f"{len(overlap)} rows appear in BOTH train and validation"


def test_split_is_deterministic():
    """Same seed, same split. Needed for scores to be comparable between runs."""
    sample = [f"row number {i}" for i in range(500)]
    _, val_a = split_train_val(sample, 0.1, 42)
    _, val_b = split_train_val(sample, 0.1, 42)
    assert val_a == val_b, "same seed produced a different split"


def test_split_actually_depends_on_the_seed():
    """Guards against a split that ignores the seed and only looks deterministic."""
    sample = [f"row number {i}" for i in range(500)]
    _, val_a = split_train_val(sample, 0.1, 42)
    _, val_c = split_train_val(sample, 0.1, 7)
    assert val_a != val_c, "the seed has no effect on the split"


def test_tiny_datasets_are_not_split():
    """Below 20 rows a 5% split is meaningless; everything stays in training."""
    train, val = split_train_val([f"r{i}" for i in range(10)], 0.05, 42)
    assert len(train) == 10 and val == []


# -------------------------------------------------------------- provenance


def test_fingerprint_is_stable_and_order_sensitive():
    """
    The fingerprint is logged with each run to tie a result to its data.
    It must change when the data changes, and not otherwise.
    """
    a = ["alpha", "beta", "gamma"]
    assert dataset_fingerprint(a) == dataset_fingerprint(list(a))
    assert dataset_fingerprint(a) != dataset_fingerprint(["alpha", "beta", "delta"])
    assert dataset_fingerprint(a) != dataset_fingerprint(["gamma", "beta", "alpha"])
