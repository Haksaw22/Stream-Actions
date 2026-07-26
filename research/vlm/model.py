"""From-scratch Decision Transformer (Chen et al., 2021) for discrete actions.

Token layout per timestep i: (return_i, state_i, action_i) -> 3K tokens.
The action at timestep i is predicted from the hidden state at the *state*
token position (3i+1), so the model never sees action_i when predicting it.

Init modes (all arms share capacity; only init differs):
    "scratch"        random init (baseline)
    "gpt2"           copy HF GPT-2 transformer blocks (dims must match the preset)
    "matched_stats"  random init matched to GPT-2 per-tensor mean/std (FPT control)
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DTConfig, state_dim_for


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, L, self.n_head, self.head_dim).transpose(1, 2)  # [B,H,L,hd]
        k = k.view(B, L, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B,H,L,L]
        causal = torch.tril(torch.ones(L, L, device=x.device, dtype=torch.bool))
        att = att.masked_fill(~causal, float("-inf"))
        if pad_mask is not None:
            key_keep = pad_mask.bool().view(B, 1, 1, L)  # block attention TO pads
            att = att.masked_fill(~key_keep, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = torch.nan_to_num(att, nan=0.0)  # fully-masked (padded) query rows -> 0
        att = self.attn_drop(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, L, C)
        return self.resid_drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(approximate="tanh"),  # == GPT-2 'gelu_new' so the gpt2 arm matches
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), pad_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class DecisionTransformer(nn.Module):
    def __init__(self, cfg: DTConfig):
        super().__init__()
        self.cfg = cfg
        self.K = cfg.context_len
        self.n_embd = cfg.n_embd
        self.act_dim = cfg.act_dim
        sd = state_dim_for(cfg.state_encoding)
        if sd < 0:
            raise NotImplementedError("image state encoder not implemented in Step 1")
        self.state_dim = sd

        self.embed_state = nn.Linear(self.state_dim, cfg.n_embd)
        self.embed_action = nn.Embedding(cfg.act_dim, cfg.n_embd)
        self.embed_return = nn.Linear(1, cfg.n_embd)
        self.embed_timestep = nn.Embedding(cfg.max_ep_len + 1, cfg.n_embd)
        self.embed_ln = nn.LayerNorm(cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList(
            [Block(cfg.n_embd, cfg.n_head, cfg.dropout) for _ in range(cfg.n_layer)]
        )
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.action_head = nn.Linear(cfg.n_embd, cfg.act_dim)

        self.apply(self._init_weights)

        if cfg.freeze_state_embed:
            for p in self.embed_state.parameters():
                p.requires_grad_(False)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    def forward(
        self,
        states: torch.Tensor,    # [B,K,state_dim]
        actions: torch.Tensor,   # [B,K] long
        returns: torch.Tensor,   # [B,K,1]
        timesteps: torch.Tensor, # [B,K] long
        mask: Optional[torch.Tensor] = None,  # [B,K] 1 real / 0 pad
    ) -> torch.Tensor:
        B, K, _ = states.shape
        t = self.embed_timestep(timesteps.clamp(max=self.cfg.max_ep_len))  # [B,K,h]
        s = self.embed_state(states) + t
        a = self.embed_action(actions) + t
        r = self.embed_return(returns) + t

        tok = torch.stack([r, s, a], dim=2).reshape(B, 3 * K, self.n_embd)  # (r,s,a) per step
        tok = self.drop(self.embed_ln(tok))

        pad = None
        if mask is not None:
            pad = torch.stack([mask, mask, mask], dim=2).reshape(B, 3 * K)

        for blk in self.blocks:
            tok = blk(tok, pad)
        tok = self.ln_f(tok)

        state_tokens = tok[:, 1::3, :]           # positions 3i+1
        return self.action_head(state_tokens)    # [B,K,act_dim]

    def loss(self, batch) -> torch.Tensor:
        states, actions, returns, timesteps, mask = batch
        logits = self.forward(states, actions, returns, timesteps, mask)
        ce = F.cross_entropy(logits.reshape(-1, self.act_dim), actions.reshape(-1),
                             reduction="none")
        m = mask.reshape(-1)
        return (ce * m).sum() / m.sum().clamp(min=1.0)

    # --- init swap-points ------------------------------------------------- #
    @classmethod
    def from_config(cls, cfg: DTConfig):
        model = cls(cfg)
        if cfg.init == "scratch":
            return model
        if cfg.init in ("gpt2", "matched_stats"):
            gpt2 = _load_gpt2(cfg.gpt2_name)
            _assert_gpt2_compatible(model, gpt2)
            if cfg.init == "gpt2":
                _copy_gpt2_blocks(model, gpt2)
            else:
                _matched_statistics_from_gpt2(model, gpt2)
            return model
        raise ValueError(f"unknown init: {cfg.init!r}")


# --------------------------------------------------------------------------- #
# GPT-2 interop. HF GPT-2 uses Conv1D (weight [in,out]); our Linear is [out,in]
# so weights are transposed on copy. For matched-stats only mean/std matter.
# --------------------------------------------------------------------------- #
def _load_gpt2(name: str):
    try:
        from transformers import GPT2Model
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install transformers to use init='gpt2'/'matched_stats'") from e
    return GPT2Model.from_pretrained(name)


def _assert_gpt2_compatible(model: "DecisionTransformer", gpt2) -> None:
    got = (model.n_embd, len(model.blocks), model.cfg.n_head)
    want = (gpt2.config.n_embd, gpt2.config.n_layer, gpt2.config.n_head)
    if got != want:
        raise ValueError(f"DT (n_embd,n_layer,n_head)={got} != GPT-2 {want}; "
                         f"set a matching --capacity preset")
    if getattr(gpt2.config, "activation_function", "gelu_new") != "gelu_new":
        raise ValueError(f"GPT-2 activation {gpt2.config.activation_function!r} != gelu_new; "
                         f"Block uses GELU(tanh) which matches gelu_new only")
    n_inner = getattr(gpt2.config, "n_inner", None)
    if n_inner not in (None, 4 * gpt2.config.n_embd):
        raise ValueError(f"GPT-2 n_inner={n_inner} != 4*n_embd; Block hardcodes a 4x MLP")


def _block_param_pairs(dt_blk: Block, hf_blk) -> List[Tuple[torch.nn.Parameter, torch.Tensor]]:
    """Pairs (dt_param, hf_tensor_oriented_for_dt)."""
    return [
        (dt_blk.attn.qkv.weight, hf_blk.attn.c_attn.weight.t()),
        (dt_blk.attn.qkv.bias, hf_blk.attn.c_attn.bias),
        (dt_blk.attn.proj.weight, hf_blk.attn.c_proj.weight.t()),
        (dt_blk.attn.proj.bias, hf_blk.attn.c_proj.bias),
        (dt_blk.ln1.weight, hf_blk.ln_1.weight),
        (dt_blk.ln1.bias, hf_blk.ln_1.bias),
        (dt_blk.ln2.weight, hf_blk.ln_2.weight),
        (dt_blk.ln2.bias, hf_blk.ln_2.bias),
        (dt_blk.mlp[0].weight, hf_blk.mlp.c_fc.weight.t()),
        (dt_blk.mlp[0].bias, hf_blk.mlp.c_fc.bias),
        (dt_blk.mlp[2].weight, hf_blk.mlp.c_proj.weight.t()),
        (dt_blk.mlp[2].bias, hf_blk.mlp.c_proj.bias),
    ]


@torch.no_grad()
def _copy_gpt2_blocks(model: "DecisionTransformer", gpt2) -> None:
    for dt_blk, hf_blk in zip(model.blocks, gpt2.h):
        for p, ref in _block_param_pairs(dt_blk, hf_blk):
            assert p.shape == ref.shape, f"shape {tuple(p.shape)} != {tuple(ref.shape)}"
            p.copy_(ref)


@torch.no_grad()
def _matched_statistics_from_gpt2(model: "DecisionTransformer", gpt2) -> None:
    """FPT control: reinit each block param to N(mean, std) of the CORRESPONDING
    GPT-2 tensor (role/position matched), preserving GPT-2's per-layer scale
    profile without any pretrained structure. Embeddings/heads stay at scratch
    (mirrors the gpt2 arm). Fails loudly if any pair is unresolved."""
    n = 0
    for dt_blk, hf_blk in zip(model.blocks, gpt2.h):
        for p, ref in _block_param_pairs(dt_blk, hf_blk):
            rf = ref.float()
            p.normal_(mean=float(rf.mean()), std=max(float(rf.std()), 1e-6))
            n += 1
    expected = len(model.blocks) * 12
    assert n == expected, f"matched_stats resolved {n}/{expected} block params"


# Public helper kept for tests / external callers.
def matched_statistics_init(model: "DecisionTransformer", gpt2_name: str = "gpt2") -> None:
    gpt2 = _load_gpt2(gpt2_name)
    _assert_gpt2_compatible(model, gpt2)
    _matched_statistics_from_gpt2(model, gpt2)


def load_gpt2_blocks(model: "DecisionTransformer", name: str = "gpt2") -> None:
    gpt2 = _load_gpt2(name)
    _assert_gpt2_compatible(model, gpt2)
    _copy_gpt2_blocks(model, gpt2)
