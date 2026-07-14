import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "train.csv"
PNG_DIR = ROOT / "png"

STOPWORDS = {
    "в", "и", "с", "его", "он", "не", "на", "но", "что", "где",
    "за", "к", "а", "—", "каждый", "от", "о", "по", "из", "у",
    "так", "все", "это", "который", "которые", "которая", "которое",
    "которого", "которых", "которому", "которыми", "для", "их", "её",
    "ее", "его", "или", "ни", "будто", "как", "же", "до", "бы",
    "ли", "то", "чтобы", "быть", "этот", "—", "–",
}

GENRE_MAP = {0: "action", 1: "comedy", 2: "drama"}
COLORS = {"action": "#e74c3c", "comedy": "#f1c40f", "drama": "#3498db"}


def load_data(path):
    texts, genres = [], []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["description"].lower())
            genres.append(int(row["genre"]))
    return texts, genres


def remove_duplicates(texts, genres):
    seen = set()
    out_texts, out_genres = [], []
    for t, g in zip(texts, genres):
        if t not in seen:
            seen.add(t)
            out_texts.append(t)
            out_genres.append(g)
    return out_texts, out_genres


def print_stats(texts, genres):
    total = len(texts)
    cnt = Counter(genres)
    print(f"Samples: {total}")
    print(f"Unique words: {len(set(' '.join(texts).split()))}")
    lengths = [len(t.split()) for t in texts]
    print(f"Words per description: avg={sum(lengths) / total:.1f}, "
          f"min={min(lengths)}, max={max(lengths)}")
    print("Class distribution:")
    for k in sorted(cnt):
        pct = cnt[k] / total * 100
        print(f"  {k} ({GENRE_MAP[k]}): {cnt[k]} ({pct:.1f}%)")


def plot_class_distribution(genres, path):
    cnt = Counter(genres)
    names = [GENRE_MAP[k] for k in sorted(cnt)]
    counts = [cnt[k] for k in sorted(cnt)]
    colors = [COLORS[n] for n in names]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, counts, color=colors)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                str(c), ha="center", fontsize=12)
    ax.set_title("Class Distribution", fontsize=14)
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"Saved {path}")


def plot_top_words(texts, genres, path, top_n=15):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for idx, g in enumerate(sorted(set(genres))):
        name = GENRE_MAP[g]
        g_texts = [t for t, gg in zip(texts, genres) if gg == g]
        words = [w for w in " ".join(g_texts).split()
                 if w not in STOPWORDS and len(w) > 2]
        top = Counter(words).most_common(top_n)

        ax = axes[idx]
        words_list = [w for w, _ in top][::-1]
        counts_list = [c for _, c in top][::-1]
        ax.barh(words_list, counts_list, color=COLORS[name])
        ax.set_title(f"{name} (top {top_n})", fontsize=13)
        ax.set_xlabel("Count")

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"Saved {path}")


def main():
    PNG_DIR.mkdir(exist_ok=True)

    texts, genres = load_data(DATA_PATH)
    print(f"Before dedup: {len(texts)}")
    texts, genres = remove_duplicates(texts, genres)
    print(f"After dedup:  {len(texts)}")

    print()
    print_stats(texts, genres)
    print()

    plot_class_distribution(genres, PNG_DIR / "class_distribution.png")
    plot_top_words(texts, genres, PNG_DIR / "top_words_per_genre.png")

    print("\nDone. Plots saved to png/")


if __name__ == "__main__":
    main()
