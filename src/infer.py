import csv
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from model import GenreClassifier

MODEL_NAME = "cointegrated/rubert-tiny2"
CACHE_DIR = str(ROOT / "weights" / "rubert-tiny2")
BATCH_SIZE = 16
MAX_LEN = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")


class TestDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len):
        self.texts = texts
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
        }


def main():
    print(f"Device: {DEVICE}")

    texts, ids = [], []
    with open(ROOT / "data" / "test.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["description"].lower())
            ids.append(int(row["id"]))
    print(f"Test: {len(texts)}")

    print(f"Loading tokenizer from {CACHE_DIR}...")
    tokenizer = AutoTokenizer.from_pretrained(CACHE_DIR)
    loader = DataLoader(
        TestDataset(texts, tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE, shuffle=False,
    )

    model = GenreClassifier(cache_dir=CACHE_DIR).to(DEVICE)
    model.load_state_dict(
        torch.load(ROOT / "best_model.pt", map_location=DEVICE, weights_only=True)
    )
    model.eval()

    all_preds = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            logits = model(input_ids, attention_mask)
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())

    with open(ROOT / "submission.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "genre"])
        for idx, pred in zip(ids, all_preds):
            writer.writerow([idx, int(pred)])

    print(f"Saved submission.csv ({len(all_preds)} predictions)")


if __name__ == "__main__":
    main()
