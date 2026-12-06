"""
Robust multimodal fusion model.

  per-modality encoder -> (missing-modality token) -> gating network (scalar weight per modality)
  -> multi-head attention over modality tokens -> classifier

Missing modalities are handled three ways:
  1. the encoder output is replaced by a learned "missing" token,
  2. the gate weight is forced to 0 (gate also sees the availability mask),
  3. the attention layer ignores that token (key padding mask) and pooling is masked.
During training, `sample_availability` randomly drops modalities (modality dropout).
"""
import torch
import torch.nn as nn

from .data import MODS


class ModalityEncoder(nn.Module):
    def __init__(self, in_dim, d, dropout):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d),
                                  nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)

    def forward(self, x):  # (B, K, D) -> (B, d)
        h, _ = self.gru(self.proj(x))
        return h.mean(1)


class RobustFusion(nn.Module):
    def __init__(self, dims, d=128, heads=4, layers=1, dropout=0.3):
        super().__init__()
        self.M = len(MODS)
        self.enc = nn.ModuleDict({m: ModalityEncoder(dims[m], d, dropout) for m in MODS})
        self.missing = nn.Parameter(torch.zeros(self.M, d))
        self.mod_embed = nn.Parameter(torch.randn(self.M, d) * 0.02)
        self.gate = nn.Sequential(nn.Linear(self.M * d + self.M, d), nn.ReLU(),
                                  nn.Linear(d, self.M))
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout,
                                           batch_first=True)
        self.mhan = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, 2))
        self.aux_heads = nn.ModuleDict({m: nn.Linear(d, 2) for m in MODS})

    def forward_with_aux(self, batch, avail):
        """Return (logits, modality_weights, aux_logits_by_modality)."""
        if avail.ndim != 2 or avail.shape[1] != self.M:
            raise ValueError(f"avail must have shape (batch, {self.M})")
        if torch.any(avail.sum(dim=1) == 0):
            raise ValueError("Each sample must have at least one available modality.")
        embs = []
        aux_logits = {}
        for i, m in enumerate(MODS):
            e = self.enc[m](batch[m])
            aux_logits[m] = self.aux_heads[m](e)
            e = torch.where(avail[:, i:i + 1] > 0, e, self.missing[i].expand_as(e))
            embs.append(e)
        E = torch.stack(embs, 1)                                        # (B, M, d)
        # Dynamic Gating Network (DGN): context-dependent modality weights.
        # Mask before softmax so weights sum to one over the modalities that exist.
        gate_logits = self.gate(torch.cat([E.flatten(1), avail], 1))
        gate_logits = gate_logits.masked_fill(avail == 0, torch.finfo(gate_logits.dtype).min)
        g = torch.softmax(gate_logits, dim=1) * avail                 # (B, M)
        tokens = E * g.unsqueeze(-1) + self.mod_embed
        H = self.mhan(tokens, src_key_padding_mask=(avail == 0))
        w = avail.unsqueeze(-1)
        pooled = (H * w).sum(1) / w.sum(1).clamp(min=1)
        return self.head(pooled), g, aux_logits

    def forward(self, batch, avail):
        """Return (logits, modality_weights).

        batch maps each modality to (B,K,D); avail is (B,M), where 1 means
        present. Each row must contain at least one available modality.
        Modality weights are normalized over available modalities and can be
        inspected as a lightweight, model-level explanation (not a clinical
        explanation or causal attribution).
        """
        logits, g, _ = self.forward_with_aux(batch, avail)
        return logits, g


def sample_availability(B, M, p_drop, device):
    """Modality dropout: each modality dropped with prob p_drop, but never all of them."""
    avail = (torch.rand(B, M, device=device) > p_drop).float()
    empty = avail.sum(1) == 0
    if empty.any():
        keep = torch.randint(0, M, (int(empty.sum()),), device=device)
        avail[empty] = 0
        avail[empty, keep] = 1
    return avail
