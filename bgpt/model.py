# Author: Aaron Herbert (AIM 5007 final project, solo).
# AI-generated: written by Claude Code (Anthropic), first on 2026-12-07, at Aaron's request.
# Ours: architecture and size budget (decoder-only GPT, 5-8M params, masked loss) from Aaron's proposal. Full record: AUTHORSHIP.md.
"""A small GPT (decoder-only transformer), written to be read.

This follows Karpathy's nanoGPT closely, with the choices from the proposal:
learned token + position embeddings, causal self-attention, pre-layer-norm
blocks and GELU feed-forward layers.

Shapes used in the comments:
    B = batch size (games), T = sequence length (tokens), C = d_model,
    H = number of heads, D = C // H (size of one head)

The one addition for this project is `return_resid=True`. It also returns
the RESIDUAL STREAM after every layer, which is what the probes read:

    resid[0]   = token embedding + position embedding (no attention yet; the
                 "embedding-only" control reads this one)
    resid[l]   = the stream after transformer block l (l = 1 .. n_layer)

The residual stream is the running sum that every block reads from and adds
to (x = x + attn(...); x = x + mlp(...)). If the model "knows" the board at
some token, that knowledge has to be somewhere in this vector.
"""

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    """Model shape. The defaults are the headline model (6,750,464 parameters)."""
    vocab_size: int = 151  # the "hop" vocabulary (bgpt/tokenizers.py)
    block_size: int = 1536  # context length: the longest sequence the model can read
    n_layer: int = 8  # number of transformer blocks
    n_head: int = 8  # attention heads per block
    d_model: int = 256  # width of the residual stream (C)
    dropout: float = 0.0  # we have far more data than parameters, so no dropout

    def to_dict(self):
        return asdict(self)


class CausalSelfAttention(nn.Module):
    """Every token looks back at earlier tokens (never forward) and pulls in
    information from them. H heads do this in parallel, each in its own
    D-dimensional subspace."""

    def __init__(self, cfg):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        # One matrix makes queries, keys and values for all heads at once.
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        # Mixes the heads' outputs back into the residual stream.
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.dropout = cfg.dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)  # each [B, T, C]
        # Split C into H heads of size D and move heads next to batch: [B, H, T, D].
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        # softmax(q k^T / sqrt(D)) v, with a causal mask: position t may only
        # attend to positions <= t. PyTorch's fused kernel does exactly this.
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # put the heads back together
        return self.proj(y)


class MLP(nn.Module):
    """The feed-forward part of a block: widen 4x, GELU, narrow again.
    Applied to every token separately (no mixing between positions)."""

    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """One transformer block, PRE-layer-norm: normalise, then attend/compute,
    then ADD the result to the residual stream. Pre-LN (as in GPT-2) keeps a
    clean "identity path" from input to output, which makes deep stacks
    train stably without careful learning-rate tuning."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # move information between tokens
        x = x + self.mlp(self.ln2(x))  # process it at each token
        return x


class GPT(nn.Module):
    """The decoder-only transformer: token and position embeddings, n_layer blocks, a final
    norm and an output layer tied to the token embeddings."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)  # what the token is
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)  # where it is
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)  # final norm before the output layer
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying: the output layer reuses the token-embedding matrix
        # (as in GPT-2). Saves parameters; "predict token i" and "read token i"
        # share one vector per token.
        self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # GPT-2 trick: shrink the layers that write INTO the residual stream by
        # 1/sqrt(2 * n_layer), so the stream's size doesn't grow with depth
        # (each block adds two such contributions).
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, include_position=True):
        """Number of parameters (tied weights counted once)."""
        n = sum(p.numel() for p in self.parameters())  # tied weights counted once
        return n if include_position else n - self.pos_emb.weight.numel()

    def forward(self, idx, targets=None, loss_mask=None, return_resid=False):
        """idx: [B, T] token ids.

        targets, loss_mask: [B, T]. If given, the loss is the mean
        cross-entropy over positions where loss_mask is True (dice, result and
        padding positions are excluded, see bgpt/dataloader.py).

        Returns (logits [B, T, vocab], loss or None, resid or None), where
        resid is a list of n_layer + 1 tensors of shape [B, T, C].
        """
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence of {T} > block_size {self.cfg.block_size}"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))  # [B, T, C]
        resid = [x] if return_resid else None
        for block in self.blocks:
            x = block(x)
            if return_resid:
                resid.append(x)
        logits = self.head(self.ln_f(x))  # [B, T, vocab]

        loss = None
        if targets is not None:
            # Per-position loss, then average over the positions we grade.
            per_token = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
            if loss_mask is None:
                loss = per_token.mean()
            else:
                m = loss_mask.reshape(-1).float()
                loss = (per_token * m).sum() / m.sum().clamp(min=1.0)
        return logits, loss, resid


def configure_optimizer(model, lr, weight_decay, betas=(0.9, 0.95)):
    """AdamW with weight decay on 2-D parameters only (as in nanoGPT): the
    weight matrices and the embedding tables. 1-D parameters (biases,
    LayerNorm gains/offsets) are not decayed: decay is meant to stop big
    matrices from growing, not to pull offsets towards zero.
    AdamW (unlike Adam + L2) applies the decay directly to the weights,
    separately from the adaptive gradient step."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


def save_checkpoint(path, model, extra=None):
    """Save the weights and config, plus any extra fields (e.g. tokens seen)."""
    torch.save({"config": model.cfg.to_dict(), "state_dict": model.state_dict(),
                **(extra or {})}, path)


def load_checkpoint(path, device="cpu"):
    """Rebuild a GPT from a checkpoint file; returns (model, the full checkpoint dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device), ckpt
