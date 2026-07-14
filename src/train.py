import csv
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from model import GenreClassifier

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True

MODEL_NAME = "cointegrated/rubert-tiny2"
CACHE_DIR = str(ROOT / "weights" / "rubert-tiny2")
BATCH_SIZE = 16
MAX_LEN = 128
LR = 1e-3
EPOCHS = 30
PATIENCE = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")


class MovieDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class SoftF1Loss(nn.Module):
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


def load_data(path):
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["description"].lower())
            labels.append(int(row["genre"]))
    return texts, labels


def remove_duplicates(texts, labels):
    seen = set()
    out_texts, out_labels = [], []
    for t, l in zip(texts, labels):
        if t not in seen:
            seen.add(t)
            out_texts.append(t)
            out_labels.append(l)
    return out_texts, out_labels


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        all_preds.extend(logits.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    f1 = f1_score(all_labels, all_preds, average="macro")
    return total_loss / len(loader), f1


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        total_loss += loss.item()

        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    f1 = f1_score(all_labels, all_preds, average="macro")
    return total_loss / len(loader), f1


def main():
    print(f"Device: {DEVICE}")
    print(f"Params: batch={BATCH_SIZE}, max_len={MAX_LEN}, lr={LR}")
    print("-" * 50)

    texts, labels = load_data(ROOT / "data" / "train.csv")
    texts, labels = remove_duplicates(texts, labels)
    print(f"Train after dedup: {len(texts)}")

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=SEED, stratify=labels,
    )
    print(f"Split: train={len(train_texts)}, val={len(val_texts)}")

    tokenizer = AutoTokenizer.from_pretrained(CACHE_DIR)

    train_loader = DataLoader(
        MovieDataset(train_texts, train_labels, tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    val_loader = DataLoader(
        MovieDataset(val_texts, val_labels, tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE, shuffle=False,
    )

    model = GenreClassifier(model_name=MODEL_NAME, cache_dir=CACHE_DIR).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {total_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = SoftF1Loss()
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0,
        num_training_steps=len(train_loader) * EPOCHS,
    )

    train_losses, val_losses, val_f1s = [], [], []
    best_f1 = 0.0
    patience_counter = 0

    print("\nTraining")
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_f1 = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
        scheduler.step()
        val_loss, val_f1 = evaluate(model, val_loader, criterion, DEVICE)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_f1s.append(val_f1)

        print(f"E{epoch:2d}  "
              f"train loss: {train_loss:.4f}  "
              f"val loss: {val_loss:.4f}  "
              f"train f1: {train_f1:.4f}  "
              f"val f1: {val_f1:.4f}", end="")

        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_counter = 0
            torch.save(model.state_dict(), ROOT / "best_model.pt")
            print("  ← best")
        else:
            patience_counter += 1
            print()
            if patience_counter >= PATIENCE:
                print(f"Early stop at epoch {epoch}")
                break

    # Re-evaluate at best checkpoint for clean final metrics
    model.load_state_dict(torch.load(ROOT / "best_model.pt", weights_only=True))
    train_loss, train_f1 = evaluate(model, train_loader, criterion, DEVICE)
    val_loss, val_f1 = evaluate(model, val_loader, criterion, DEVICE)

    print(f"\nTrain Loss:     {train_loss:.4f}")
    print(f"Train Macro F1: {train_f1:.4f}")
    print(f"Val Loss:       {val_loss:.4f}")
    print(f"Val Macro F1:   {val_f1:.4f}")
    print(f"Final Macro F1 (test by platform): <score from submission.csv>")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(train_losses, label="train")
    ax1.plot(val_losses, label="val")
    ax1.set_title("Loss")
    ax1.legend()
    ax2.plot(val_f1s, label="val macro f1")
    ax2.set_title("Macro F1")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(ROOT / "png" / "loss_f1_curves.png", dpi=150)
    print("Saved png/loss_f1_curves.png")


if __name__ == "__main__":
    main()
