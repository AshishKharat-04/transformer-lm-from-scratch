"""Attention for the Part 2 comparison: MHA / GQA / MQA via n_kv_heads, plus Multi-Head Latent Attention (MLA)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Causal self-attention with n_heads query heads and n_kv_heads key/value heads.

    n_kv_heads == n_heads -> MHA, 1 < n_kv_heads < n_heads -> GQA, n_kv_heads == 1 -> MQA.
    Each kv head is shared by n_rep = n_heads // n_kv_heads query heads.
    """

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, max_seq_len: int, dropout: float = 0.0, attention_scale=None):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads   # how many query heads share each kv head
        self.d_head = d_model // n_heads
        # Keep the Part 1.4 scaling setting. None -> standard 1/sqrt(d_head).
        self.attention_scale = (1.0 / math.sqrt(self.d_head)) if attention_scale is None else float(attention_scale)

        # one query head per query head as before; keys/values only get n_kv_heads heads
        # (smaller k/v projections whenever n_kv_heads < n_heads -> fewer params and a smaller KV cache)
        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.out_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # project: q -> (B, n_heads, T, d_head), k and v -> (B, n_kv_heads, T, d_head)
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)

        # copy each kv head n_rep times so every query head has a matching k/v
        # e.g. 4 query heads, 2 kv heads: [k0, k1] -> [k0, k0, k1, k1]
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        # same attention as Part 1: scaled scores, causal mask, softmax, weighted sum of values
        scores = (q @ k.transpose(-2, -1)) * self.attention_scale
        scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
        attn = self.attn_dropout(F.softmax(scores, dim=-1))
        z = attn @ v

        # join the heads back to (B, T, C) and apply the output projection
        z = z.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(z))


class MultiHeadLatentAttention(nn.Module):
    """Part 2-only joint KV compression; use the equations in Part 2.1.

    C = X W_D (one shared low-rank latent), Q = X W_Q, K = C W_UK, V = C W_UV.
    Only C (width kv_latent_dim) would need caching at inference, but every head still
    gets its own K and V, rebuilt from that latent.
    """

    def __init__(self, d_model, n_heads, kv_latent_dim, max_seq_len,
                 dropout=0.0, attention_scale=None):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert 0 < kv_latent_dim < d_model, "kv_latent_dim must be between 0 and d_model"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.kv_latent_dim = kv_latent_dim
        self.attention_scale = (1.0 / math.sqrt(self.d_head)) if attention_scale is None else float(attention_scale)

        # bias-free projections with the names; no nonlinearity or norm between them
        self.q_proj = nn.Linear(d_model, d_model, bias=False)              # W_Q
        self.kv_down_proj = nn.Linear(d_model, kv_latent_dim, bias=False)  # W_D, shared by K and V
        self.k_up_proj = nn.Linear(kv_latent_dim, d_model, bias=False)     # W_UK
        self.v_up_proj = nn.Linear(kv_latent_dim, d_model, bias=False)     # W_UV
        self.out_proj = nn.Linear(d_model, d_model, bias=False)            # W_O

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x):
        B, T, D = x.shape

        # compress once into the shared latent, then rebuild full K and V from that same latent
        c = self.kv_down_proj(x)                 # (B, T, r)
        q = self.q_proj(x)                       # (B, T, D)
        k = self.k_up_proj(c)                    # (B, T, D)
        v = self.v_up_proj(c)                    # (B, T, D)

        # split into H heads of width d_head: (B, H, T, d_head)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # standard causal scaled attention per head
        scores = (q @ k.transpose(-2, -1)) * self.attention_scale
        scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
        attn = self.attn_dropout(F.softmax(scores, dim=-1))
        z = attn @ v

        # concatenate heads and project out
        z = z.transpose(1, 2).contiguous().view(B, T, D)
        return self.resid_dropout(self.out_proj(z))
