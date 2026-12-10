import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab: int = 6400
    width: int = 512
    layers: int = 8
    heads: int = 8
    kv_heads: int = 4
    hidden: int = 1280
    context: int = 384


def rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return torch.cat([left * cos - right * sin, right * cos + left * sin], -1)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.head_dim = c.width // c.heads
        self.kv_width = c.kv_heads * self.head_dim
        self.attn_norm = nn.RMSNorm(c.width, eps=1e-5)
        self.ffn_norm = nn.RMSNorm(c.width, eps=1e-5)
        self.qkv = nn.Linear(c.width, c.width + 2 * self.kv_width, bias=False)
        self.proj = nn.Linear(c.width, c.width, bias=False)
        self.gate_up = nn.Linear(c.width, 2 * c.hidden, bias=False)
        self.down = nn.Linear(c.hidden, c.width, bias=False)

    def forward(self, x, cos, sin):
        c = self.c
        batch, length, _ = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).split([c.width, self.kv_width, self.kv_width], dim=-1)
        q = q.view(batch, length, c.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, c.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, c.kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        h = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v,
                                           is_causal=True, enable_gqa=True)
        x = x + self.proj(h.transpose(1, 2).reshape(batch, length, c.width))
        gate, up = self.gate_up(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class GPT(nn.Module):
    def __init__(self, c=Config()):
        super().__init__()
        self.config = c
        self.embed = nn.Embedding(c.vocab, c.width)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.layers)])
        self.norm = nn.RMSNorm(c.width, eps=1e-5)
        dim = c.width // c.heads
        inv = 10000.0 ** (-torch.arange(0, dim, 2).float() / dim)
        angles = torch.outer(torch.arange(c.context), inv)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        for mod in self.modules():
            if isinstance(mod, (nn.Embedding, nn.Linear)):
                nn.init.normal_(mod.weight, std=0.02)
        for block in self.blocks:
            for proj in (block.proj, block.down):
                nn.init.normal_(proj.weight, std=0.02 / math.sqrt(2 * c.layers))

    def forward(self, ids, last=False):
        n = ids.shape[1]
        h = self.embed(ids)
        for block in self.blocks:
            h = block(h, self.cos[:n], self.sin[:n])
        if last:
            h = h[:, -1:]
        return F.linear(self.norm(h), self.embed.weight)

    def save(self, path, meta):
        path = Path(path)
        tmp = path.with_suffix(".partial")
        state = {k: v.detach().to(device="cpu", dtype=torch.bfloat16) for k, v in self.state_dict().items()}
        torch.save({"config": asdict(self.config), "model": state, "meta": meta}, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path, device):
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(Config(**state["config"]))
        model.load_state_dict(state["model"])
        return model.to(device).eval()
