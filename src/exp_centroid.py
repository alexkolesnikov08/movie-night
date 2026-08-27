"""Эксперимент 2: копеечный Nearest Centroid.

4 способа усреднения * 2 метрики (cosine/euclidean) = 8 конфигов.
Инференс: 3 вектора-центроида, argmin(dist).

Запуск:
  python src/exp_centroid.py --emb e5_small
  python src/exp_centroid.py --emb e5_small --emb-dir embeddings/e5_small_query
  python src/exp_centroid.py --emb e5_small --cv 5   # 5-fold CV
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from utils import (
    filter_embeddings_by_indices,
    load_train_data,
    make_split_indices,
    remove_duplicates,
)

# ---------- агрегации ----------
def l2_normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / max(n, 1e-12)


def l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return x / norms


def centroid_mean(vecs: np.ndarray) -> np.ndarray:
    return vecs.mean(axis=0)


def centroid_norm_mean(vecs: np.ndarray) -> np.ndarray:
    # среднее уже L2-нормированных векторов -> затем нормируем центроид
    # если вход уже нормирован, это эквивалентно mean + renorm
    m = vecs.mean(axis=0)
    return l2_normalize(m)


def centroid_median(vecs: np.ndarray) -> np.ndarray:
    return np.median(vecs, axis=0)


def centroid_trimmed_mean(vecs: np.ndarray, trim_ratio=0.10) -> np.ndarray:
    """Отбросить 10% самых далеких от mean (по косинусу) и усреднить остатки."""
    if len(vecs) <= 5:
        return vecs.mean(axis=0)
    mean = vecs.mean(axis=0)
    mean = l2_normalize(mean)
    # вектора предполагаются L2-нормированными -> косинус = dot
    # для ненормированных - считаем косинус явно
    vecs_norm = l2_normalize_rows(vecs)
    sims = vecs_norm @ mean  # косинус близость к mean
    # далекие = низкие sims
    k_keep = max(1, int(len(vecs) * (1 - trim_ratio)))
    # индексы самых близких (high sim)
    keep_idx = np.argsort(sims)[-k_keep:]
    trimmed = vecs[keep_idx]
    return trimmed.mean(axis=0)


CENTROID_FUNCS = {
    "mean": centroid_mean,
    "norm_mean": centroid_norm_mean,
    "median": centroid_median,
    "trimmed_mean": lambda x: centroid_trimmed_mean(x, 0.10),
}


# ---------- дистанции ----------
def predict_cosine(query: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Cosine distance = 1 - cosine_sim. Для L2-нормированных = 1 - dot."""
    q = l2_normalize_rows(query)
    c = l2_normalize_rows(centroids)
    sims = q @ c.T  # [N, 3]
    return np.argmax(sims, axis=1)  # макс косинус = мин дистанция


def predict_euclidean(query: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    # ||q - c||^2 = ||q||^2 + ||c||^2 -2 q c
    # без нормировки - честный евклид
    # считаем через broadcasting
    diff = query[:, None, :] - centroids[None, :, :]  # [N, 3, D]
    dists = np.linalg.norm(diff, axis=2)  # [N, 3]
    return np.argmin(dists, axis=1)


PREDICT_FUNCS = {
    "cosine": predict_cosine,
    "euclidean": predict_euclidean,
}


def compute_centroids(train_emb: np.ndarray, train_labels: np.ndarray, agg_name: str):
    func = CENTROID_FUNCS[agg_name]
    centroids = []
    for cls in [0, 1, 2]:
        vecs = train_emb[train_labels == cls]
        c = func(vecs)
        centroids.append(c)
    centroids = np.stack(centroids, axis=0)  # [3, D]
    # для cosine нормируем центроиды (для euclidean оставляем как есть, но нормировка не мешает)
    # оставим сырые, normalize делается внутри predict
    return centroids


def evaluate_split(train_emb, train_labels, val_emb, val_labels, agg, metric):
    centroids = compute_centroids(train_emb, train_labels, agg)
    pred_fn = PREDICT_FUNCS[metric]
    preds = pred_fn(val_emb, centroids)
    f1 = f1_score(val_labels, preds, average="macro")
    return f1, preds, centroids


def load_embeddings(emb_key: str, emb_dir: str | None):
    if emb_dir:
        d = Path(emb_dir)
    else:
        # авто-поиск: embeddings/e5_small*, берем первый
        candidates = sorted((ROOT / "embeddings").glob(f"{emb_key}*"))
        if not candidates:
            raise FileNotFoundError(f"No embeddings found for {emb_key} in embeddings/")
        # предпочитаем с query префиксом
        d = None
        for c in candidates:
            if "query" in c.name:
                d = c
                break
        d = d or candidates[0]
        print(f"[exp_centroid] Auto-selected embedding dir: {d}")

    train_emb = np.load(d / "train.npy")
    train_labels = np.load(d / "train_labels.npy")
    # meta
    meta = {}
    if (d / "meta.json").exists():
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    print(f"[exp_centroid] Loaded {d}: train {train_emb.shape}, meta={meta}")
    return train_emb, train_labels, d, meta


def main():
    parser = argparse.ArgumentParser(description="Nearest Centroid experiment")
    parser.add_argument("--emb", choices=["e5_small", "rubert_tiny2"], default="e5_small")
    parser.add_argument("--emb-dir", type=str, default=None, help="путь к папке embeddings")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv", type=int, default=0, help="если >0, то Stratified KFold CV")
    parser.add_argument("--save-centroids", action="store_true", help="сохранить лучшие центроиды в embeddings/")
    args = parser.parse_args()

    train_emb_full, train_labels_full, emb_dir, meta = load_embeddings(args.emb, args.emb_dir)

    # дедуп: фильтруем эмбеддинги по тем же индексам что и тексты
    texts, labels, ids = load_train_data()
    assert len(labels) == len(train_emb_full), f"mismatch {len(labels)} vs {len(train_emb_full)}"
    _, _, _, keep_idx = remove_duplicates(texts, labels, ids)
    print(f"[exp_centroid] Dedup: {len(labels)} -> {len(keep_idx)}")
    train_emb = filter_embeddings_by_indices(train_emb_full, keep_idx)
    train_labels = np.array([labels[i] for i in keep_idx], dtype=np.int64)
    # ids уже не нужны для метрики

    dim = train_emb.shape[1]
    print(f"[exp_centroid] After dedup: {train_emb.shape}, labels {np.bincount(train_labels)}")

    results = []

    if args.cv and args.cv > 1:
        print(f"\n[exp_centroid] Running {args.cv}-fold CV...")
        skf = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=args.seed)
        for agg in CENTROID_FUNCS:
            for metric in PREDICT_FUNCS:
                f1s = []
                for train_idx, val_idx in skf.split(train_emb, train_labels):
                    tr_emb, val_emb = train_emb[train_idx], train_emb[val_idx]
                    tr_lab, val_lab = train_labels[train_idx], train_labels[val_idx]
                    f1, _, _ = evaluate_split(tr_emb, tr_lab, val_emb, val_lab, agg, metric)
                    f1s.append(f1)
                mean_f1 = float(np.mean(f1s))
                std_f1 = float(np.std(f1s))
                results.append((agg, metric, mean_f1, std_f1))
                print(f"  {agg:13s} + {metric:9s} -> CV MacroF1 {mean_f1:.4f} ± {std_f1:.4f}")
    else:
        # single stratified split как в train.py
        train_idx, val_idx = make_split_indices(train_labels, test_size=args.test_size, seed=args.seed)
        tr_emb, val_emb = train_emb[train_idx], train_emb[val_idx]
        tr_lab, val_lab = train_labels[train_idx], train_labels[val_idx]
        print(f"[exp_centroid] Split: train {len(tr_emb)}, val {len(val_emb)}")

        for agg in CENTROID_FUNCS:
            for metric in PREDICT_FUNCS:
                f1, preds, centroids = evaluate_split(tr_emb, tr_lab, val_emb, val_lab, agg, metric)
                results.append((agg, metric, f1, 0.0, preds, centroids, val_lab))
                print(f"  {agg:13s} + {metric:9s} -> MacroF1 {f1:.4f}")

        # детальный отчет для лучшего конфига
        best = max(results, key=lambda x: x[2])
        agg, metric, f1, _, preds, centroids, val_lab = best
        print(f"\n[exp_centroid] BEST: {agg} + {metric} -> {f1:.4f}")
        print(classification_report(val_lab, preds, target_names=["action", "comedy", "drama"], digits=4))

        # сохранить центроиды лучшего конфига
        if args.save_centroids:
            out = emb_dir / f"centroids_best_{agg}_{metric}.npy"
            np.save(out, centroids)
            print(f"[exp_centroid] Saved centroids {centroids.shape} -> {out}")
            # также сохраним meta
            with open(emb_dir / f"centroids_best_{agg}_{metric}.json", "w", encoding="utf-8") as f:
                json.dump({"agg": agg, "metric": metric, "f1": f1, "dim": dim}, f, indent=2)

    # сводная таблица
    print("\n[exp_centroid] Summary (sorted by F1):")
    # унифицируем формат: для CV и single split первые 4 поля одинаковы
    summary = [(r[0], r[1], r[2]) for r in results]
    summary = sorted(summary, key=lambda x: x[2], reverse=True)
    for agg, metric, f1 in summary:
        print(f"  {f1:.4f}  {agg:13s}  {metric}")

    # сохранить лог
    log_path = ROOT / "png" / "experiments" / f"centroid_{args.emb}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(
            [{"agg": a, "metric": m, "f1": float(f)} for a, m, f in summary],
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[exp_centroid] Log -> {log_path}")

    # инференс на test: использовать лучший центроид, обученный на FULL train (не split)
    # чтобы дать submission
    best_agg, best_metric, _ = summary[0]
    print(f"\n[exp_centroid] Retrain on FULL train with {best_agg}+{best_metric} for submission...")
    centroids_full = compute_centroids(train_emb, train_labels, best_agg)
    # загрузить test эмбеддинги
    test_emb = np.load(emb_dir / "test.npy")
    test_ids = np.load(emb_dir / "test_ids.npy")
    pred_fn = PREDICT_FUNCS[best_metric]
    test_preds = pred_fn(test_emb, centroids_full)
    # сохранить submission
    import csv

    out_csv = ROOT / f"submission_centroid_{args.emb}_{best_agg}_{best_metric}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "genre"])
        for tid, p in zip(test_ids, test_preds):
            w.writerow([int(tid), int(p)])
    print(f"[exp_centroid] Submission -> {out_csv} ({len(test_preds)} rows)")
    # сохранить центроиды full
    np.save(emb_dir / f"centroids_full_{best_agg}_{best_metric}.npy", centroids_full)
    print(f"[exp_centroid] Full centroids -> {emb_dir}/centroids_full_{best_agg}_{best_metric}.npy")


if __name__ == "__main__":
    main()
