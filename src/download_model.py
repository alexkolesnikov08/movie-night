from pathlib import Path

from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "cointegrated/rubert-tiny2"
SAVE_DIR = Path(__file__).resolve().parent.parent / "weights" / "rubert-tiny2"


def main():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)

    tokenizer.save_pretrained(str(SAVE_DIR))
    model.save_pretrained(str(SAVE_DIR))

    print(f"Saved {MODEL_NAME} to {SAVE_DIR}")


if __name__ == "__main__":
    main()
