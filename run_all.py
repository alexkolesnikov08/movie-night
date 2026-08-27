"""Оркестратор: один вектор -> три эксперимента.

Запуск:
  python run_all.py --emb e5_small            # полный пайплайн
  python run_all.py --skip-vectorize          # если embeddings уже есть
  python run_all.py --emb e5_small --quick    # урезанный грид для проверки

На M1 Pro полный проход ~ 5-7 мин (векторизация 30с + centroid 1с + catboost 2мин + mlp 1мин)
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(cmd, **kwargs):
    print(f"\n{'='*60}\n$ {' '.join(cmd)}\n{'='*60}")
    t0 = time.time()
    result = subprocess.run(cmd, **kwargs)
    dt = time.time() - t0
    if result.returncode != 0:
        print(f"FAILED after {dt:.1f}s (code {result.returncode})")
        sys.exit(result.returncode)
    print(f"OK in {dt:.1f}s")
    return result


def main():
    parser = argparse.ArgumentParser(description="Run all experiments")
    parser.add_argument("--emb", choices=["e5_small", "rubert_tiny2"], default="e5_small")
    parser.add_argument("--skip-vectorize", action="store_true", help="пропустить векторизацию")
    parser.add_argument("--quick", action="store_true", help="быстрый прогон для проверки")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    print(f"ROOT={ROOT}, emb={args.emb}, quick={args.quick}")

    if not args.skip_vectorize:
        cmd = [sys.executable, "src/vectorize.py", "--model", args.emb, "--device", args.device]
        if args.emb == "e5_small":
            cmd += ["--prefix", "query"]
        run(cmd, cwd=ROOT)
    else:
        print("[skip] vectorize")

    # 1. Centroid - самый быстрый, сразу видим baseline
    run([sys.executable, "src/exp_centroid.py", "--emb", args.emb], cwd=ROOT)

    # 2. CatBoost
    if args.quick:
        run(
            [
                sys.executable,
                "src/exp_catboost.py",
                "--emb",
                args.emb,
                "--depths",
                "6",
                "8",
                "--lrs",
                "0.05",
                "--l2s",
                "3",
                "--iterations",
                "300",
                "--max-configs",
                "2",
            ],
            cwd=ROOT,
        )
    else:
        run([sys.executable, "src/exp_catboost.py", "--emb", args.emb], cwd=ROOT)

    # 3. MLP
    if args.quick:
        run(
            [sys.executable, "src/exp_mlp.py", "--emb", args.emb, "--epochs", "10", "--patience", "3"],
            cwd=ROOT,
        )
    else:
        run([sys.executable, "src/exp_mlp.py", "--emb", args.emb], cwd=ROOT)

    print("\n" + "=" * 60)
    print("ALL DONE")
    print("=" * 60)
    print("Результаты:")
    print("  - Centroid:  png/experiments/centroid_*.json + submission_centroid_*.csv")
    print("  - CatBoost:  png/experiments/catboost_*.json + submission_catboost_*.csv")
    print("  - MLP:       png/experiments/mlp_*.json + submission_mlp_*.csv")
    # сводка
    for p in sorted((ROOT / "png" / "experiments").glob("*.json")):
        print(f"  log: {p}")
    for p in sorted(ROOT.glob("submission_*.csv")):
        print(f"  submission: {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
