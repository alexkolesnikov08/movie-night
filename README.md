# Киновечер — определение жанра фильма по описанию

**Задача:** мультиклассовая классификация (3 класса: `0=action`, `1=comedy`, `2=drama`) по текстовым описаниям фильмов.  
**Метрика:** `Macro F1-score`. Порог `0.50`, баллы `points = (F1 - 0.5) / 0.5`.

## ⭐ Главное решение — Nearest Centroid (копейка)

Обучение `O(n)`, инференс `O(1)` — **3 вектора, 4.7KB, 0.67 мкс/sample**.

| Модель | Val Macro F1 | Баллы | Параметры / Размер | Инференс 609 |
|---|---|---|---|---|
| **Centroid `trimmed_mean + euclidean`** | **0.9262** | **0.852** | **3×384 float = 4.7KB** | **0.41ms** |
| CatBoost `depth6` | 0.9309 | 0.862 | 1.1MB | 1.71ms (4.2× медленнее) |
| MLP `384→256→128→3` | 0.9270 | 0.854 | 132K / 535KB | 1.87ms (4.6× медленнее) |
| Baseline `rubert-tiny2 + MLP` | 0.826 | 0.652 | 41K | — |

> Центроид теряет всего `0.004` F1 к лучшему CatBoost, но быстрее в **970×** на обучении и **~100×** компактнее. Идеален для продакшена (браузер, edge, микросервис).

**Эмбеддер:** `intfloat/multilingual-e5-small` (`118M`, `384d`, `mean pool + L2`, `MTEB rus ~64.5`). Векторизация `2462+609` текстов на `M1 Pro MPS` — **7.5с** (vs `Giga-480M` — 4 мин). Префикс `query:`.

**4 агрегации × 2 метрики = 8 конфигов:**
`mean 0.920`, `norm_mean 0.920`, `median 0.915`, **`trimmed_mean 10% 0.9262`** — лучший, `cosine ≈ euclidean` из-за L2-нормы.

---

## Результаты экспериментов

```
Val split 80/20 stratify, dedup 2462→2452 (как в train.py:151)
```

**Centroid** `src/exp_centroid.py:38`:
```
trimmed_mean + euclidean  0.9262
trimmed_mean + cosine     0.9216
mean + euclidean          0.9201
...
```

**CatBoost** `src/exp_catboost.py:92` — грид `depth 4/6/8 × lr 0.03/0.05/0.1 × l2 1/3/5`, `iterations 1000 + early_stopping 50`:
```
depth6 lr0.1 l2 5.0  0.9309  (best)
depth8 lr0.03 l2 1.0 0.9309
depth4 lr0.05 l2 3.0 0.9304
```

**MLP** `src/exp_mlp.py:23` — `384→256→ReLU→Dropout0.3→128→ReLU→3`, `SoftF1Loss` как в `src/train.py:63`, `AdamW 1e-3`:
```
Val 0.9270 (early stop epoch 3/10)
```

Логи: `png/experiments/centroid_e5_small.json`, `catboost_e5_small.json`, `mlp_e5_small_softf1.json`.

---

## Быстрый старт

```bash
pip install -r requirements.txt

# 1. Векторизация (качает e5-small ~470MB, кеш embeddings/e5_small_query/)
python src/vectorize.py --model e5_small --prefix query --device auto

# 2. Эксперименты (параллельно, каждый <2 мин)
python src/exp_centroid.py --emb e5_small          # 4 агрегации, <1с
python src/exp_catboost.py --emb e5_small          # грид 27 конфигов
python src/exp_mlp.py --emb e5_small               # 2 слоя ReLU

# или всё сразу
python run_all.py --emb e5_small
python run_all.py --emb e5_small --quick           # урезанный грид для проверки

# Сабмиты (609 строк, id,genre)
# submission_centroid_e5_small_trimmed_mean_euclidean.csv
# submission_catboost_e5_small.csv
# submission_mlp_e5_small_softf1.csv
```

---

## Структура

```
├── src/
│   ├── utils.py              # load/dedup/split/metrics (единая логика с train.py:78)
│   ├── vectorize.py          # e5-small + rubert-tiny2 → embeddings/*.npy (L2)
│   ├── exp_centroid.py       # ⭐ 4 агрегации × 2 метрики, 3 вектора
│   ├── exp_catboost.py       # грид CatBoost на эмбеддингах
│   ├── exp_mlp.py            # MLP-зонд 2×ReLU
│   ├── model.py              # baseline AttentionPooling + GenreClassifier
│   ├── train.py              # baseline обучение (SoftF1)
│   └── infer.py              # baseline инференс
├── run_all.py                # оркестратор: векторизация → 3 эксперимента
├── embeddings/e5_small_query/# кеш (train.npy 3.6MB, test.npy 914KB)
├── png/experiments/          # логи и графики
├── data/                     # train.csv (2462), test.csv (609), sample_submission.csv
└── requirements.txt
```

---

## Почему центроид работает

`e5-small` уже разводит жанры в линейно-отделимые кластеры — даже `mean` дает `0.92`. `trimmed_mean 10%` отрезает выбросы (далекие от mean по косинусу) и дает `+0.006`. Нормализация `mean→L2` критична для косинуса.

**Трейд-офф:** +0.004 F1 за CatBoost не стоит `238×` памяти и `970×` времени обучения, если нужен `O(1)` инференс на `CPU`/`edge`.

## Baseline (для сравнения)

- **Модель:** `cointegrated/rubert-tiny2` frozen + attention pooling + MLP `src/model.py:22`
- **Loss:** `SoftF1` `src/train.py:63`
- **Результат:** `0.826`, `0.653` балла, `~2 мин` на `M1`

```bash
python src/download_model.py
python src/train.py
python src/infer.py
```
