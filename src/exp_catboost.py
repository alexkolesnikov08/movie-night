"""Эксперимент 1: CatBoost поверх эмбеддингов.

Грид по depth/lr/l2/iterations, early stopping по val MacroF1.
Параллелить на Xeon: thread_count=40, но грид последовательный (или parallel via catboost).

Запуск:
  python src/exp_catboost.py --emb e5_small
  python src/exp_catboost.py --emb e5_small --depths 4 6 8 --iterations 500
  python src/exp_catboost.py --emb e5_small --cv 5  # 5-fold для надежности
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import StratifiedKFold

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from utils import filter_embeddings_by_indices, load_train_data, make_split_indices, remove_duplicates

try:
    from catboost import CatBoostClassifier, Pool
except ImportError as e:
    raise ImportError("catboost not installed. pip install catboost") from e


def load_embeddings(emb_key: str, emb_dir: str | None):
    if emb_dir:
        d = Path(emb_dir)
    else:
        candidates = sorted((ROOT / "embeddings").glob(f"{emb_key}*"))
        if not candidates:
            raise FileNotFoundError(f"No embeddings for {emb_key} in embeddings/")
        d = None
        for c in candidates:
            if "query" in c.name:
                d = c
                break
        d = d or candidates[0]
        print(f"[catboost] Auto-selected {d}")
    train_emb = np.load(d / "train.npy")
    train_labels = np.load(d / "train_labels.npy")
    meta = {}
    if (d / "meta.json").exists():
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    print(f"[catboost] Loaded {d}: {train_emb.shape}, meta={meta}")
    return train_emb, train_labels, d, meta


def train_one_config(tr_emb, tr_lab, val_emb, val_lab, params):
    """Обучить один CatBoost и вернуть f1, модель, время."""
    model = CatBoostClassifier(
        **params,
        verbose=False,
        # catboost сам сделает early stopping по eval_set
    )
    t0 = time.time()
    model.fit(
        tr_emb,
        tr_lab,
        eval_set=(val_emb, val_lab),
        verbose=False,
    )
    dt = time.time() - t0
    preds = model.predict(val_emb).ravel().astype(int)
    f1 = f1_score(val_lab, preds, average="macro")
    return f1, preds, model, dt


def main():
    parser = argparse.ArgumentParser(description="CatBoost on embeddings")
    parser.add_argument("--emb", choices=["e5_small", "rubert_tiny2"], default="e5_small")
    parser.add_argument("--emb-dir", type=str, default=None)
    parser.add_argument("--depths", nargs="+", type=int, default=[4, 6, 8, 10])
    parser.add_argument("--lrs", nargs="+", type=float, default=[0.03, 0.05, 0.1])
    parser.add_argument("--l2s", nargs="+", type=float, default=[1, 3, 5])
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--early-stopping", type=int, default=50)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv", type=int, default=0, help="K-fold CV, 0 = single split")
    parser.add_argument("--threads", type=int, default=-1, help="-1 = auto, 40 for Xeon")
    parser.add_argument("--max-configs", type=int, default=0, help="ограничить грид для дебага")
    args = parser.parse_args()

    if args.threads == -1:
        import os

        threads = os.cpu_count() or 4
    else:
        threads = args.threads
    print(f"[catboost] threads={threads}, iterations={args.iterations}, early_stopping={args.early_stopping}")

    train_emb_full, train_labels_full, emb_dir, meta = load_embeddings(args.emb, args.emb_dir)

    texts, labels, ids = load_train_data()
    assert len(labels) == len(train_emb_full)
    _, _, _, keep_idx = remove_duplicates(texts, labels, ids)
    print(f"[catboost] Dedup {len(labels)} -> {len(keep_idx)}")
    train_emb = filter_embeddings_by_indices(train_emb_full, keep_idx)
    train_labels = np.array([labels[i] for i in keep_idx], dtype=np.int64)
    print(f"[catboost] After dedup {train_emb.shape}, bincount {np.bincount(train_labels)}")

    # грид
    grid = list(itertools.product(args.depths, args.lrs, args.l2s))
    if args.max_configs and len(grid) > args.max_configs:
        grid = grid[: args.max_configs]
        print(f"[catboost] Limited to {args.max_configs} configs")
    print(f"[catboost] Grid size {len(grid)}: depths={args.depths}, lrs={args.lrs}, l2s={args.l2s}")

    base_params = dict(
        loss_function="MultiClass",
        classes_count=3,
        iterations=args.iterations,
        early_stopping_rounds=args.early_stopping,
        random_seed=args.seed,
        thread_count=threads,
        auto_class_weights=None,  # пробуем без, можно Balanced
    )

    results = []

    if args.cv and args.cv > 1:
        print(f"\n[catboost] Running {args.cv}-fold CV grid search...")
        skf = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=args.seed)
        for depth, lr, l2 in grid:
            params = {**base_params, "depth": depth, "learning_rate": lr, "l2_leaf_reg": l2}
            f1s = []
            for fold, (tr_idx, val_idx) in enumerate(skf.split(train_emb, train_labels)):
                tr_emb, val_emb = train_emb[tr_idx], train_emb[val_idx]
                tr_lab, val_lab = train_labels[tr_idx], train_labels[val_idx]
                f1, _, _, _ = train_one_config(tr_emb, tr_lab, val_emb, val_lab, params)
                f1s.append(f1)
            mean_f1 = float(np.mean(f1s))
            std_f1 = float(np.std(f1s))
            results.append((depth, lr, l2, mean_f1, std_f1))
            print(f"  depth={depth} lr={lr} l2={l2} -> CV MacroF1 {mean_f1:.4f} ± {std_f1:.4f}")
    else:
        train_idx, val_idx = make_split_indices(train_labels, test_size=args.test_size, seed=args.seed)
        tr_emb, val_emb = train_emb[train_idx], train_emb[val_idx]
        tr_lab, val_lab = train_labels[train_idx], train_labels[val_idx]
        print(f"[catboost] Single split train {len(tr_emb)} val {len(val_emb)}")

        best_f1 = -1
        best_model = None
        best_cfg = None
        for depth, lr, l2 in grid:
            params = {**base_params, "depth": depth, "learning_rate": lr, "l2_leaf_reg": l2}
            f1, preds, model, dt = train_one_config(tr_emb, tr_lab, val_emb, val_lab, params)
            results.append((depth, lr, l2, f1, dt))
            print(f"  depth={depth:2d} lr={lr:.3f} l2={l2} -> F1 {f1:.4f} best_iter {model.get_best_iteration()} time {dt:.1f}s")
            if f1 > best_f1:
                best_f1 = f1
                best_model = model
                best_cfg = (depth, lr, l2)

        print(f"\n[catboost] BEST depth={best_cfg[0]} lr={best_cfg[1]} l2={best_cfg[2]} -> F1 {best_f1:.4f}")
        # детальный репорт
        preds = best_model.predict(val_emb).ravel().astype(int)
        print(classification_report(val_lab, preds, target_names=["action", "comedy", "drama"], digits=4))
        # сохранить лучшую модель
        out_model = ROOT / f"catboost_best_{args.emb}.cbm"
        best_model.save_model(str(out_model))
        print(f"[catboost] Saved best model -> {out_model}")

        # сохранить предссказания для анализа
        # ретрейн на full для submission
        print(f"\n[catboost] Retrain on FULL train with best cfg for submission...")
        full_params = {**base_params, "depth": best_cfg[0], "learning_rate": best_cfg[1], "l2_leaf_reg": best_cfg[2]}
        # без early stopping на full - используем best_iteration из val
        best_iter = best_model.get_best_iteration()
        if best_iter is None or best_iter < 10:
            best_iter = args.iterations
        full_params["iterations"] = best_iter + 10  # небольшой запас
        full_params.pop("early_stopping_rounds", None)
        full_model = CatBoostClassifier(**full_params, verbose=False)
        full_model.fit(train_emb, train_labels, verbose=False)
        test_emb = np.load(emb_dir / "test.npy")
        test_ids = np.load(emb_dir / "test_ids.npy")
        test_preds = full_model.predict(test_emb).ravel().astype(int)
        import csv

        out_csv = ROOT / f"submission_catboost_{args.emb}.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "genre"])
            for tid, p in zip(test_ids, test_preds):
                w.writerow([int(tid), int(p)])
        print(f"[catboost] Submission -> {out_csv}")
        full_model.save_model(str(ROOT / f"catboost_full_{args.emb}.cbm"))
        print(f"[catboost] Full model -> catboost_full_{args.emb}.cbm")

    # лог грида
    log_path = ROOT / "png" / "experiments" / f"catboost_{args.emb}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if args.cv:
        log_data = [{"depth": d, "lr": lr, "l2": l2, "f1_mean": m, "f1_std": s} for d, lr, l2, m, s in results]
    else:
        log_data = [{"depth": d, "lr": lr, "l2": l2, "f1": f, "time": t} for d, lr, l2, f, t in results]
        log_data = sorted(log_data, key=lambda x: x["f1"], reverse=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)
    print(f"[catboost] Log -> {log_path}")
    print("\n[catboost] Top 5:")
    for r in log_data[:5]:
        print(f"  {r}")


if __name__ == "__main__":
    main()
