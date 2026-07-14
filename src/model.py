import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

from transformers import AutoModel


class AttentionPooling(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.query = nn.Parameter(torch.randn(hidden_size))

    def forward(self, x, mask=None):
        scores = torch.matmul(x, self.query)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        weights = torch.softmax(scores, dim=-1)
        return torch.matmul(weights.unsqueeze(1), x).squeeze(1)


class GenreClassifier(nn.Module):
    def __init__(self, model_name="cointegrated/rubert-tiny2",
                 cache_dir="weights/rubert-tiny2", hidden_size=128,
                 num_classes=3, dropout=0.2):
        super().__init__()
        local_path = Path(cache_dir).resolve()
        if local_path.exists():
            self.bert = AutoModel.from_pretrained(str(local_path))
        else:
            self.bert = AutoModel.from_pretrained(model_name, cache_dir=cache_dir)
        self.bert.eval()
        for p in self.bert.parameters():
            p.requires_grad = False

        bert_dim = self.bert.config.hidden_size
        self.pooling = AttentionPooling(bert_dim)
        self.norm = nn.LayerNorm(bert_dim)
        self.fc1 = nn.Linear(bert_dim, hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.pooling(outputs.last_hidden_state, attention_mask)
        pooled = self.norm(pooled)
        x = self.relu(self.fc1(pooled))
        x = self.dropout(x)
        return self.fc2(x)

    def train(self, mode=True):
        super().train(mode)
        self.bert.eval()
        return self
