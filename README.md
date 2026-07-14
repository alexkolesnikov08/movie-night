# Киновечер — определение жанра фильма по описанию

**Задача:** мультиклассовая классификация (3 класса: action, comedy, drama) текстовых описаний фильмов.

**Метрика:** Macro F1-score.

**Результат:** 0.826 на тесте, 0.653 балла (порог прохождения 0.50).

## Решение

- **Модель:** `cointegrated/rubert-tiny2` (frozen) + attention pooling + MLP голова
- **Loss:** Soft F1 (оптимизирует Macro F1 напрямую)
- **Обучение:** только голова (41K параметров), ~2 мин на M1
- **Регуляризация:** early stopping, dropout 0.2, LayerNorm

## Использование

```bash
pip install -r requirements.txt
python3 src/download_model.py   # скачать веса rubert-tiny2
python3 src/analyze_data.py     # EDA, графики в png/
python3 src/train.py            # обучение, best_model.pt
python3 src/infer.py            # инференс → submission.csv
```

## Структура

```
├── src/                  # скрипты
│   ├── download_model.py # загрузка модели
│   ├── analyze_data.py   # анализ данных + графики
│   ├── model.py          # архитектура (AttentionPooling + GenreClassifier)
│   ├── train.py          # цикл обучения
│   └── infer.py          # инференс → сабмит
├── data/                 # датасет (train.csv, test.csv)
├── png/                  # графики
└── requirements.txt
```
