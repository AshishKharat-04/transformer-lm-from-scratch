"""Decoder-only Transformer LM built from torch.nn.Transformer* building blocks."""
import math
from dataclasses import dataclass
import torch
import torch.nn as nn


@dataclass
class BuiltinLMConfig:
    vocab_size: int
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 1024
    max_seq_len: int = 256
    dropout: float = 0.1
    norm_first: bool = False


def sinusoidal_positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
    """(max_len, d_model) sinusoidal PE, same formula as model_arch.py (copied so this file is self-contained)."""
    assert d_model % 2 == 0, "d_model must be even for sinusoidal PE"
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    inv_freq = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(pos * inv_freq)
    pe[:, 1::2] = torch.cos(pos * inv_freq)
    return pe


class BuiltinDecoderLM(nn.Module):
    """
    GPT-style decoder-only LM built on nn.TransformerEncoderLayer + a causal mask.
    """

    def __init__(self, cfg: BuiltinLMConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        pe = sinusoidal_positional_encoding(cfg.max_seq_len, cfg.d_model)
        self.register_buffer("pos_emb", pe, persistent=False)

        # n_layers copies of PyTorch's encoder layer; with a causal mask this behaves as a decoder-only stack
        layer = nn.TransformerEncoderLayer(d_model=cfg.d_model, nhead=cfg.n_heads, dim_feedforward=cfg.d_ff,
                                           dropout=cfg.dropout, activation="gelu", batch_first=True,
                                           norm_first=cfg.norm_first)
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers, enable_nested_tensor=False)

        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

        # same init as the from-scratch model (Part 1): N(0, 0.02) weights, zero biases, embedding std 1/sqrt(d_model)
        self.apply(self._init_weights)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=cfg.d_model ** -0.5)

    @staticmethod
    def _init_weights(module):
        """Normal(0, 0.02) for Linear/Embedding and the packed q/k/v weight of MultiheadAttention; zero biases."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)
        if isinstance(module, nn.MultiheadAttention):
            nn.init.normal_(module.in_proj_weight, mean=0.0, std=0.02)
            if module.in_proj_bias is not None:
                nn.init.zeros_(module.in_proj_bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        assert T <= self.cfg.max_seq_len, f"sequence length {T} exceeds max_seq_len {self.cfg.max_seq_len}"
        # scaled token embeddings + sinusoidal positions (same as the from-scratch model)
        x = self.tok_emb(idx) * math.sqrt(self.cfg.d_model) + self.pos_emb[:T].unsqueeze(0)

        # float causal mask: 0 where position t may attend (j <= t), -inf for future positions (j > t)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=idx.device, dtype=x.dtype)

        x = self.encoder(x, mask=causal_mask, is_causal=True)
        x = self.ln_f(x)
        return self.head(x)
