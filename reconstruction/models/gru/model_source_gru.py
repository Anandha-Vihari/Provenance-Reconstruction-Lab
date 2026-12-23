import torch
import torch.nn as nn


class GRUEventTypeModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.gru = nn.GRU(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, token_ids, return_hidden=False):
        embedded = self.embedding(token_ids)
        _, hidden = self.gru(embedded)
        fused = torch.cat((hidden[-2], hidden[-1]), dim=1)
        logits = self.fc(fused)
        if return_hidden:
            return logits, fused
        return logits
