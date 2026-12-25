"""The one transformer block the S3Gen decoder uses: pre-norm self-attention and a GELU feed-forward.

Replaces upstream's version, which is built from `diffusers` classes. Parameter names are the same,
so the checkpoints load unchanged.
"""

import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head):
        super().__init__()
        self.heads = heads
        inner = heads * dim_head
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_k = nn.Linear(dim, inner, bias=False)
        self.to_v = nn.Linear(dim, inner, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(inner, dim), nn.Identity()])

    def forward(self, x, attention_mask=None):
        b, t, _ = x.shape
        q, k, v = (f(x).view(b, t, self.heads, -1).transpose(1, 2) for f in (self.to_q, self.to_k, self.to_v))
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1)    # additive bias (B, T, T), the same for every head
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        return self.to_out[0](x.transpose(1, 2).reshape(b, t, -1))


class GELU(nn.Module):
    def __init__(self, dim, inner):
        super().__init__()
        self.proj = nn.Linear(dim, inner)

    def forward(self, x):
        return F.gelu(self.proj(x))


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.ModuleList([GELU(dim, dim * mult), nn.Identity(), nn.Linear(dim * mult, dim)])

    def forward(self, x):
        for module in self.net:
            x = module(x)
        return x


class BasicTransformerBlock(nn.Module):
    def __init__(self, dim, num_attention_heads, attention_head_dim, dropout=0.0, activation_fn="gelu"):
        super().__init__()
        if activation_fn != "gelu" or dropout:
            raise ValueError("Only the settings of the released checkpoints are supported.")
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = Attention(dim, num_attention_heads, attention_head_dim)
        self.norm3 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim)

    def forward(self, hidden_states, attention_mask=None, timestep=None):
        hidden_states = hidden_states + self.attn1(self.norm1(hidden_states), attention_mask)
        return hidden_states + self.ff(self.norm3(hidden_states))
