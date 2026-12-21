"""
Phase 2 — Acquisition et gestion des données.

Loading and splitting the distillation dataset. One module, used by both the
training script and the data-validation tests, so the split used in training
is provably the same one the tests check and the promotion gate scores on.

The split is SEEDED. That is the whole point: a validation score is only
comparable between two runs if the held-out rows do not move.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "data" / "training_data.jsonl"

DEFAULT_SEED = 42
DEFAULT_VAL_SPLIT = 0.05


def load_texts(
    path: str | Path = DEFAULT_DATASET, limit: int | None = None
) -> list[str]:
    """Read the `text` field of every row in a .jsonl dataset."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"dataset not found: {dataset_path}")

    texts: list[str] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            if limit is not None and i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "text" in record and record["text"].strip():
                texts.append(record["text"])
    return texts


def split_train_val(
    texts: list[str],
    val_split: float = DEFAULT_VAL_SPLIT,
    seed: int = DEFAULT_SEED,
) -> tuple[list[str], list[str]]:
    """
    Deterministic train/validation split.

    Same seed, same split, every time. The held-out rows are therefore the
    same during training, during evaluation, and inside the promotion gate.
    """
    if val_split <= 0 or len(texts) < 20:
        return texts, []

    rng = random.Random(seed)
    indices = list(range(len(texts)))
    rng.shuffle(indices)

    n_val = max(1, int(len(texts) * val_split))
    val_idx = set(indices[:n_val])

    train_texts = [t for i, t in enumerate(texts) if i not in val_idx]
    val_texts = [t for i, t in enumerate(texts) if i in val_idx]
    return train_texts, val_texts


def dataset_fingerprint(texts: list[str]) -> str:
    """
    Content hash of the dataset.

    Logged with every training run, so any result can be traced back to the
    exact data that produced it. Without this, "we retrained and the score
    changed" has no explanation.
    """
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()[:16]
