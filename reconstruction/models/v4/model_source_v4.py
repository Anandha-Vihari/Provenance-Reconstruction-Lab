import torch
import torch.nn as nn
import torch.nn.functional as F

class HybridReconstructionModelV4(nn.Module):
    def __init__(self, vocab_sizes, embedding_dim=32, graph_hidden_dim=64, gru_hidden_dim=64, max_missing=5):
        super().__init__()
        self.max_missing = max_missing
        self.event_emb = nn.Embedding(vocab_sizes['event'], embedding_dim, padding_idx=0)
        self.src_emb = nn.Embedding(vocab_sizes['source'], embedding_dim, padding_idx=0)
        self.dst_emb = nn.Embedding(vocab_sizes['destination'], embedding_dim, padding_idx=0)

        self.graph_encoder = nn.Sequential(
            nn.Linear(6, graph_hidden_dim),
            nn.ReLU(),
            nn.Linear(graph_hidden_dim, embedding_dim),
            nn.LayerNorm(embedding_dim)
        )
        input_dim = embedding_dim * 4
        self.bigru = nn.GRU(input_size=input_dim, hidden_size=gru_hidden_dim, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        fused_dim = gru_hidden_dim * 2
        self.fusion = nn.Sequential(nn.Linear(fused_dim, fused_dim), nn.ReLU(), nn.Dropout(0.2))
        self.gap_detector = nn.Linear(fused_dim, 1)
        self.count_classifier = nn.Linear(fused_dim, max_missing + 1)
        self.event_classifier = nn.Linear(fused_dim, vocab_sizes['event'])
        self.src_classifier = nn.Linear(fused_dim, vocab_sizes['source'])
        self.dst_classifier = nn.Linear(fused_dim, vocab_sizes['destination'])
        self.pos_regressor = nn.Linear(fused_dim, 1)

    def forward(self, event_types, src_types, dst_types, graph_feats, seq_lens):
        batch_size = event_types.size(0)
        evt_emb = self.event_emb(event_types)
        s_emb = self.src_emb(src_types)
        d_emb = self.dst_emb(dst_types)
        g_emb = self.graph_encoder(graph_feats)
        x_in = torch.cat([evt_emb, s_emb, d_emb, g_emb], dim=-1)
        gru_out, _ = self.bigru(x_in)
        fused_seq = []
        for i in range(batch_size):
            length = seq_lens[i].item()
            seq_repr = gru_out[i, :length].mean(dim=0)
            fused_seq.append(seq_repr)
        fused_seq = torch.stack(fused_seq, dim=0)
        fused_seq = self.fusion(fused_seq)
        gap_prob = torch.sigmoid(self.gap_detector(fused_seq)).squeeze(-1)
        count_logits = self.count_classifier(fused_seq)
        pred_events, pred_srcs, pred_dsts, pred_positions = [], [], [], []
        for m in range(self.max_missing):
            pred_events.append(self.event_classifier(fused_seq))
            pred_srcs.append(self.src_classifier(fused_seq))
            pred_dsts.append(self.dst_classifier(fused_seq))
            pred_positions.append(torch.sigmoid(self.pos_regressor(fused_seq)).squeeze(-1))
        return {
            'gap_prob': gap_prob,
            'count_logits': count_logits,
            'pred_events': torch.stack(pred_events, dim=1),
            'pred_srcs': torch.stack(pred_srcs, dim=1),
            'pred_dsts': torch.stack(pred_dsts, dim=1),
            'pred_positions': torch.stack(pred_positions, dim=1)
        }