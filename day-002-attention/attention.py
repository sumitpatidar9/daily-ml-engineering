"""Scaled dot-product attention and multi-head attention from scratch in PyTorch."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(q, k, v, mask=None):
    """
    q:    (..., seq_q, d_k)
    k:    (..., seq_k, d_k)
    v:    (..., seq_k, d_v)
    mask: bool tensor broadcastable to (..., seq_q, seq_k), True = attend, False = block

    returns: output (..., seq_q, d_v), attention weights (..., seq_q, seq_k)
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)  # scale keeps softmax out of saturation

    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))

    weights = torch.softmax(scores, dim=-1)
    return weights @ v, weights


def causal_mask(seq_len, device=None):
    """Lower-triangular mask: position i can only attend to positions <= i."""
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def _split_heads(self, x):
        # (batch, seq, d_model) -> (batch, heads, seq, d_head)
        batch, seq, _ = x.shape
        return x.view(batch, seq, self.num_heads, self.d_head).transpose(1, 2)

    def _merge_heads(self, x):
        # (batch, heads, seq, d_head) -> (batch, seq, d_model)
        batch, _, seq, _ = x.shape
        return x.transpose(1, 2).contiguous().view(batch, seq, self.num_heads * self.d_head)

    def forward(self, query, key, value, mask=None):
        q = self._split_heads(self.w_q(query))
        k = self._split_heads(self.w_k(key))
        v = self._split_heads(self.w_v(value))

        out, weights = scaled_dot_product_attention(q, k, v, mask)
        return self.w_o(self._merge_heads(out)), weights


if __name__ == "__main__":
    torch.manual_seed(0)
    batch, seq, d_model, heads = 2, 6, 32, 4
    x = torch.randn(batch, seq, d_model)
    mask = causal_mask(seq)

    # 1. scaled dot-product attention vs PyTorch's built-in
    q, k, v = torch.randn(3, batch, heads, seq, d_model // heads)
    ours, _ = scaled_dot_product_attention(q, k, v, mask)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    print("sdpa matches torch:", torch.allclose(ours, ref, atol=1e-6))

    # 2. multi-head self-attention vs nn.MultiheadAttention with the same weights
    mha = MultiHeadAttention(d_model, heads)
    ref_mha = nn.MultiheadAttention(d_model, heads, batch_first=True)
    with torch.no_grad():
        ref_mha.in_proj_weight.copy_(torch.cat([mha.w_q.weight, mha.w_k.weight, mha.w_v.weight]))
        ref_mha.in_proj_bias.copy_(torch.cat([mha.w_q.bias, mha.w_k.bias, mha.w_v.bias]))
        ref_mha.out_proj.weight.copy_(mha.w_o.weight)
        ref_mha.out_proj.bias.copy_(mha.w_o.bias)

    ours, weights = mha(x, x, x, mask)
    ref, _ = ref_mha(x, x, x, attn_mask=~mask, need_weights=False)  # torch uses True = block
    print("mha matches torch: ", torch.allclose(ours, ref, atol=1e-6))

    # 3. sanity checks on the attention weights
    print("weights shape:     ", tuple(weights.shape))
    print("rows sum to 1:     ", torch.allclose(weights.sum(-1), torch.ones(batch, heads, seq)))
    print("no future leakage: ", bool((weights.triu(1) == 0).all()))
