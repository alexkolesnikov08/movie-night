"""Векторизация датасета через легковесный эмбеддер.

Основной: intfloat/multilingual-e5-small (118M, 384d, mean pool + L2)
Опционально: cointegrated/rubert-tiny2 для сравнения.

Кеш: embeddings/e5_small/{train.npy,test.npy,train_ids.npy,test_ids.npy,meta.json}
     embeddings/rubert_tiny2/{...}

Запуск:
  python src/vectorize.py --model e5_small
  python src/vectorize.py --model e5_small --prefix query
  python src/vectorize.py --model rubert_tiny2
  python src/vectorize.py --model all   # оба

Префикс для e5:
  --prefix query   -> "query: {text}" (рекомендовано для e5)
  --prefix none    -> сырой текст (симметричная задача)
  По умолчанию query.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# --- конфиги моделей ---
MODELS = {
    "e5_small": {
        "hf_name": "intfloat/multilingual-e5-small",
        "dim": 384,
        "max_len": 512,
        "needs_prefix": True,
    },
    "rubert_tiny2": {
        "hf_name": "cointegrated/rubert-tiny2",
        "dim": 312,
        "max_len": 128,  # как в src/train.py:29
        "needs_prefix": False,
    },
}

DEVICE_HINT = "cuda"  # будет авто-детект внутри sentence-transformers


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return x / norms


def load_texts():
    """Загрузка текстов как в src/utils.py, но сырые (без lower - эмбеддер кейс-чувствителен)."""
    import csv

    train_texts, train_labels, train_ids = [], [], []
    with open(ROOT / "data" / "train.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            train_texts.append(row["description"])
            train_labels.append(int(row["genre"]))
            train_ids.append(int(row["id"]))

    test_texts, test_ids = [], []
    with open(ROOT / "data" / "test.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            test_texts.append(row["description"])
            test_ids.append(int(row["id"]))

    return (train_texts, train_labels, train_ids), (test_texts, test_ids)


def get_device():
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def encode_e5(texts, model_name, prefix="query", batch_size=64, device=None):
    """Кодирование через sentence-transformers."""
    from sentence_transformers import SentenceTransformer

    device = device or get_device()
    print(f"[e5] Loading {model_name} on {device} ...")
    model = SentenceTransformer(model_name, device=device)

    # e5 рекомендует query: / passage: префиксы
    if prefix == "query":
        texts = [f"query: {t}" for t in texts]
        print(f"[e5] Using prefix 'query:' for {len(texts)} texts")
    elif prefix == "passage":
        texts = [f"passage: {t}" for t in texts]

    # SentenceTransformer сам делает mean pooling + нормализацию если normalize=True
    # Но для e5 надо явно normalize_embeddings=True
    print(f"[e5] Encoding {len(texts)} texts, batch={batch_size} ...")
    t0 = time.time()
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    dt = time.time() - t0
    print(f"[e5] Done in {dt:.1f}s, shape={emb.shape}, {len(texts)/dt:.1f} texts/sec")
    # уже L2 нормированы
    return emb.astype(np.float32)


def encode_rubert(texts, model_name="cointegrated/rubert-tiny2", batch_size=32, max_len=128, device=None):
    """Ручное кодирование rubert-tiny2 через transformers (mean pooling + L2)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    device = device or get_device()
    print(f"[rubert] Loading {model_name} on {device} ...")

    # пробуем локальный кеш weights/rubert-tiny2 как в src/model.py:27
    local = ROOT / "weights" / "rubert-tiny2"
    hf_path = str(local) if local.exists() else model_name
    print(f"[rubert] path={hf_path}")

    tok = AutoTokenizer.from_pretrained(hf_path, local_files_only=local.exists())
    mdl = AutoModel.from_pretrained(hf_path, local_files_only=local.exists())
    mdl.eval()
    mdl.to(device)

    all_embs = []
    print(f"[rubert] Encoding {len(texts)} texts, batch={batch_size}, max_len={max_len} ...")
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(
                batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = mdl(**enc).last_hidden_state  # [B, L, H]
            mask = enc["attention_mask"].unsqueeze(-1).float()  # [B, L, 1]
            # mean pooling по не-паддинговым токенам
            summed = (out * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-6)
            emb = summed / counts
            emb = F.normalize(emb, p=2, dim=1)
            all_embs.append(emb.cpu().numpy())
            if (i // batch_size) % 20 == 0:
                print(f"  batch {i//batch_size+1}/{(len(texts)+batch_size-1)//batch_size}")

    emb = np.concatenate(all_embs, axis=0).astype(np.float32)
    dt = time.time() - t0
    print(f"[rubert] Done in {dt:.1f}s, shape={emb.shape}, {len(texts)/dt:.1f} texts/sec")
    return emb


def save_embeddings(emb_train, emb_test, train_ids, test_ids, model_key: str, prefix: str):
    out_dir = ROOT / "embeddings" / model_key
    if prefix and prefix != "none":
        # для e5 с префиксом храним отдельно чтобы не перезатереть
        out_dir = ROOT / "embeddings" / f"{model_key}_{prefix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "train.npy", emb_train)
    np.save(out_dir / "test.npy", emb_test)
    np.save(out_dir / "train_ids.npy", np.array(train_ids))
    np.save(out_dir / "test_ids.npy", np.array(test_ids))
    # также сохраним лейблы для удобства
    import csv

    labels = []
    with open(ROOT / "data" / "train.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels.append(int(row["genre"]))
    np.save(out_dir / "train_labels.npy", np.array(labels, dtype=np.int64))

    meta = {
        "model": MODELS[model_key]["hf_name"],
        "dim": int(emb_train.shape[1]),
        "train_shape": list(emb_train.shape),
        "test_shape": list(emb_test.shape),
        "prefix": prefix,
        "normalized": True,
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[save] {out_dir}/train.npy {emb_train.shape}")
    print(f"[save] {out_dir}/test.npy {emb_test.shape}")
    print(f"[save] meta: {meta}")
    return out_dir


def main():
    parser = argparse.ArgumentParser(description="Vectorize dataset")
    parser.add_argument(
        "--model",
        choices=["e5_small", "rubert_tiny2", "all"],
        default="e5_small",
        help="какой эмбеддер использовать",
    )
    parser.add_argument(
        "--prefix",
        choices=["query", "passage", "none"],
        default="query",
        help="префикс для e5 (query/passage/none)",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="переопределить batch")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda", "auto"], default="auto")
    args = parser.parse_args()

    device = None if args.device == "auto" else args.device
    if device is None:
        device = get_device()
    print(f"Device: {device}")
    print(f"Model: {args.model}, prefix: {args.prefix}")

    (train_texts, train_labels, train_ids), (test_texts, test_ids) = load_texts()
    print(f"Train: {len(train_texts)}, Test: {len(test_texts)}")

    models_to_run = []
    if args.model == "all":
        models_to_run = ["e5_small", "rubert_tiny2"]
    else:
        models_to_run = [args.model]

    for mkey in models_to_run:
        cfg = MODELS[mkey]
        batch = args.batch_size or (64 if mkey == "e5_small" else 32)

        if mkey == "e5_small":
            prefix = args.prefix if cfg["needs_prefix"] else "none"
            emb_train = encode_e5(train_texts, cfg["hf_name"], prefix=prefix, batch_size=batch, device=device)
            emb_test = encode_e5(test_texts, cfg["hf_name"], prefix=prefix, batch_size=batch, device=device)
        elif mkey == "rubert_tiny2":
            prefix = "none"
            emb_train = encode_rubert(
                train_texts, cfg["hf_name"], batch_size=batch, max_len=cfg["max_len"], device=device
            )
            emb_test = encode_rubert(
                test_texts, cfg["hf_name"], batch_size=batch, max_len=cfg["max_len"], device=device
            )
        else:
            raise ValueError(mkey)

        # sanity: проверить L2 нормы ~1
        norms = np.linalg.norm(emb_train[:5], axis=1)
        print(f"[{mkey}] L2 norms sample: {norms}")

        save_embeddings(emb_train, emb_test, train_ids, test_ids, mkey, prefix)

    print("\nDone. Embeddings cached. Далее:")
    print("  python src/exp_centroid.py --emb e5_small")
    print("  python src/exp_catboost.py --emb e5_small")
    print("  python src/exp_mlp.py --emb e5_small")


if __name__ == "__main__":
    main()
