"""Эксперимент 3: MLP-зонд поверх эмбеддингов.

Архитектура: 384 -> 256 -> ReLU -> Dropout -> 128 -> ReLU -> Dropout -> 3
Альтернатива CatBoost, но линейные слои лучше режут плотные эмбеддинги.
Обучается на CPU/MPS быстро (<1 мин).

Запуск:
  python src/exp_mlp.py --emb e5_small
  python src/exp_mlp.py --emb e5_small --hidden 256 --epochs 50
  python src/exp_mlp.py --emb e5_small --loss softf1
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from utils import SEED, filter_embeddings_by_indices, load_train_data, make_split_indices, remove_duplicates, set_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


class EmbDataset(Dataset):
    def __init__(self, embs, labels=None):
        self.embs = torch.from_numpy(embs).float()
        self.labels = torch.from_numpy(labels).long() if labels is not None else None

    def __len__(self):
        return len(self.embs)

    def __getitem__(self, idx):
        if self.labels is not None:
            return self.embs[idx], self.labels[idx]
        return self.embs[idx]


class MLPProbe(nn.Module):
    def __init__(self, in_dim=384, hidden=256, hidden2=128, dropout=0.3, num_classes=3):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden2)
        self.norm2 = nn.LayerNorm(hidden2)
        self.fc3 = nn.Linear(hidden2, num_classes)
        self.drop = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.norm1(self.fc1(x)))
        x = self.drop(x)
        x = self.relu(self.norm2(self.fc2(x)))
        x = self.drop(x)
        return self.fc3(x)


class SoftF1Loss(nn.Module):
    """Как в src/train.py:63"""

    def __init__(self, epsilon=1e-7):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=probs.size(1)).float()
        tp = (probs * targets_one_hot).sum(dim=0)
        fp = (probs * (1 - targets_one_hot)).sum(dim=0)
        fn = ((1 - probs) * targets_one_hot).sum(dim=0)
        f1 = (2 * tp + self.epsilon) / (2 * tp + fp + fn + self.epsilon)
        return 1 - f1.mean()


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        all_preds.extend(logits.argmax(dim=1).cpu().numpy())
        all_labels.extend(yb.cpu().numpy())
    f1 = f1_score(all_labels, all_preds, average="macro")
    return total_loss / len(loader), f1


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += loss.item()
        all_preds.extend(logits.argmax(dim=1).cpu().numpy())
        all_labels.extend(yb.cpu().numpy())
    f1 = f1_score(all_labels, all_preds, average="macro")
    return total_loss / len(loader), f1, np.array(all_preds), np.array(all_labels)


def load_embeddings(emb_key: str, emb_dir: str | None):
    if emb_dir:
        d = Path(emb_dir)
    else:
        candidates = sorted((ROOT / "embeddings").glob(f"{emb_key}*"))
        if not candidates:
            raise FileNotFoundError(f"No embeddings for {emb_key}")
        d = None
        for c in candidates:
            if "query" in c.name:
                d = c
                break
        d = d or candidates[0]
        print(f"[mlp] Auto-selected {d}")
    train_emb = np.load(d / "train.npy")
    train_labels = np.load(d / "train_labels.npy")
    meta = {}
    if (d / "meta.json").exists():
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    print(f"[mlp] Loaded {d}: {train_emb.shape}, meta={meta}")
    return train_emb, train_labels, d, meta


def main():
    parser = argparse.ArgumentParser(description="MLP probe on embeddings")
    parser.add_argument("--emb", choices=["e5_small", "rubert_tiny2"], default="e5_small")
    parser.add_argument("--emb-dir", type=str, default=None)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--hidden2", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--loss", choices=["ce", "softf1"], default="softf1")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    print(f"Device: {DEVICE}, loss: {args.loss}, hidden: {args.hidden}->{args.hidden2}")

    train_emb_full, train_labels_full, emb_dir, meta = load_embeddings(args.emb, args.emb_dir)

    texts, labels, ids = load_train_data()
    assert len(labels) == len(train_emb_full)
    _, _, _, keep_idx = remove_duplicates(texts, labels, ids)
    print(f"[mlp] Dedup {len(labels)} -> {len(keep_idx)}")
    train_emb = filter_embeddings_by_indices(train_emb_full, keep_idx)
    train_labels = np.array([labels[i] for i in keep_idx], dtype=np.int64)
    in_dim = train_emb.shape[1]
    print(f"[mlp] After dedup {train_emb.shape}, bincount {np.bincount(train_labels)}")

    train_idx, val_idx = make_split_indices(train_labels, test_size=args.test_size, seed=args.seed)
    tr_emb, val_emb = train_emb[train_idx], train_emb[val_idx]
    tr_lab, val_lab = train_labels[train_idx], train_labels[val_idx]
    print(f"[mlp] Split train {len(tr_emb)} val {len(val_emb)}")

    train_ds = EmbDataset(tr_emb, tr_lab)
    val_ds = EmbDataset(val_emb, val_lab)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = MLPProbe(in_dim=in_dim, hidden=args.hidden, hidden2=args.hidden2, dropout=args.dropout).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[mlp] Params: {total_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = SoftF1Loss() if args.loss == "softf1" else nn.CrossEntropyLoss()
    # scheduler как в train.py
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_f1 = -1
    patience_cnt = 0
    best_state = None
    train_losses, val_losses, val_f1s = [], [], []

    print("\nTraining MLP")
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_f1 = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss, val_f1, _, _ = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step(val_f1)

        train_losses.append(tr_loss)
        val_losses.append(val_loss)
        val_f1s.append(val_f1)

        is_best = val_f1 > best_f1
        if is_best:
            best_f1 = val_f1
            patience_cnt = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"E{epoch:02d}  tr_loss {tr_loss:.4f} val_loss {val_loss:.4f} tr_f1 {tr_f1:.4f} val_f1 {val_f1:.4f}  <- best")
        else:
            patience_cnt += 1
            print(f"E{epoch:02d}  tr_loss {tr_loss:.4f} val_loss {val_loss:.4f} tr_f1 {tr_f1:.4f} val_f1 {val_f1:.4f}")
            if patience_cnt >= args.patience:
                print(f"Early stop at epoch {epoch}")
                break

    # восстановить лучшее
    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    # финальная оценка
    tr_loss, tr_f1, _, _ = evaluate(model, DataLoader(EmbDataset(tr_emb, tr_lab), batch_size=64), criterion, DEVICE)
    val_loss, val_f1, val_preds, val_true = evaluate(model, val_loader, criterion, DEVICE)
    print(f"\n[mlp] Train loss {tr_loss:.4f} F1 {tr_f1:.4f}")
    print(f"[mlp] Val   loss {val_loss:.4f} F1 {val_f1:.4f}")
    print(classification_report(val_true, val_preds, target_names=["action", "comedy", "drama"], digits=4))

    # сохранить модель
    out_model = ROOT / f"best_mlp_{args.emb}_{args.loss}.pt"
    torch.save(model.state_dict(), out_model)
    print(f"[mlp] Saved -> {out_model}")

    # графики
    try:
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(train_losses, label="train")
        ax1.plot(val_losses, label="val")
        ax1.set_title("MLP Loss")
        ax1.legend()
        ax2.plot(val_f1s, label="val macro f1", color="green")
        ax2.set_title(f"MLP Macro F1 (best {best_f1:.4f})")
        ax2.legend()
        plt.tight_layout()
        out_png = ROOT / "png" / "experiments" / f"mlp_{args.emb}_{args.loss}.png"
        out_png.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_png, dpi=150)
        print(f"[mlp] Plot -> {out_png}")
    except Exception as e:
        print(f"[mlp] Plot failed: {e}")

    # лог
    log_path = ROOT / "png" / "experiments" / f"mlp_{args.emb}_{args.loss}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(
            {"in_dim": in_dim, "hidden": args.hidden, "hidden2": args.hidden2, "val_f1": float(val_f1), "best_f1": float(best_f1)},
            f,
            indent=2,
        )

    # submission на full train (ретрейн с best epoch)
    print(f"\n[mlp] Retrain on FULL train for submission (best epoch ~ {np.argmax(val_f1s)+1})...")
    full_ds = EmbDataset(train_emb, train_labels)
    full_loader = DataLoader(full_ds, batch_size=args.batch_size, shuffle=True)
    # ретрейн с нуля на full тот же кол-во эпох что и best
    best_epoch = int(np.argmax(val_f1s) + 1)
    model_full = MLPProbe(in_dim=in_dim, hidden=args.hidden, hidden2=args.hidden2, dropout=args.dropout).to(DEVICE)
    opt_full = torch.optim.AdamW(model_full.parameters(), lr=args.lr)
    for epoch in range(1, best_epoch + 1):
        train_epoch(model_full, full_loader, opt_full, criterion, DEVICE)
        if epoch % 5 == 0 or epoch == best_epoch:
            print(f"  full epoch {epoch}/{best_epoch}")

    # инференс test
    test_emb = np.load(emb_dir / "test.npy")
    test_ids = np.load(emb_dir / "test_ids.npy")
    model_full.eval()
    test_preds = []
    with torch.no_grad():
        for i in range(0, len(test_emb), 64):
            batch = torch.from_numpy(test_emb[i : i + 64]).float().to(DEVICE)
            logits = model_full(batch)
            test_preds.extend(logits.argmax(dim=1).cpu().numpy())
    test_preds = np.array(test_preds, dtype=int)

    import csv

    out_csv = ROOT / f"submission_mlp_{args.emb}_{args.loss}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "genre"])
        for tid, p in zip(test_ids, test_preds):
            w.writerow([int(tid), int(p)])
    print(f"[mlp] Submission -> {out_csv}")
    torch.save(model_full.state_dict(), ROOT / f"best_mlp_full_{args.emb}_{args.loss}.pt")


if __name__ == "__main__":
    main()
