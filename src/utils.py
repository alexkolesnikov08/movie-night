"""Общие утилиты для всех экспериментов.

Единая логика загрузки/дедупа/сплита как в src/train.py:78,88,151
чтобы метрики были сравнимы.
"""
import csv
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent

SEED = 42
GENRE_MAP = {0: "action", 1: "comedy", 2: "drama"}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_train_data(path: Path | str = None):
    """Загрузка train.csv -> texts, labels, ids."""
    path = Path(path) if path else ROOT / "data" / "train.csv"
    texts, labels, ids = [], [], []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["description"])
            labels.append(int(row["genre"]))
            ids.append(int(row["id"]))
    return texts, labels, ids


def load_test_data(path: Path | str = None):
    """Загрузка test.csv -> texts, ids."""
    path = Path(path) if path else ROOT / "data" / "test.csv"
    texts, ids = [], []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["description"])
            ids.append(int(row["id"]))
    return texts, ids


def remove_duplicates(texts, labels, ids=None):
    """Дедуп по lower(description) как в train.py:88. Сохраняет первый."""
    seen = set()
    out_texts, out_labels, out_ids = [], [], [] if ids is not None else None
    out_indices = []  # индексы исходных строк, прошедших фильтр
    for idx, (t, l) in enumerate(zip(texts, labels)):
        key = t.lower().strip()
        if key not in seen:
            seen.add(key)
            out_texts.append(t)
            out_labels.append(l)
            if ids is not None:
                out_ids.append(ids[idx])
            out_indices.append(idx)
    if ids is not None:
        return out_texts, out_labels, out_ids, out_indices
    return out_texts, out_labels, out_indices


def filter_embeddings_by_indices(embeddings: np.ndarray, indices):
    """Отфильтровать матрицу эмбеддингов по сохранённым индексам дедупа."""
    return embeddings[np.array(indices)]


def make_split(texts, labels, test_size=0.2, seed=SEED):
    """Stratified split 80/20 как в train.py:151."""
    return train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )


def make_split_indices(labels, test_size=0.2, seed=SEED):
    """Вернуть train/val индексы для уже векторизованных данных."""
    n = len(labels)
    indices = np.arange(n)
    train_idx, val_idx = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=labels
    )
    return train_idx, val_idx


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro")


def print_report(y_true, y_pred):
    print(classification_report(y_true, y_pred, target_names=["action", "comedy", "drama"], digits=4))
    print(f"Macro F1: {macro_f1(y_true, y_pred):.4f}")


def save_submission(ids, preds, path: Path | str):
    path = Path(path)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "genre"])
        for i, p in zip(ids, preds):
            w.writerow([i, int(p)])
    print(f"Saved {path} ({len(preds)} rows)")
