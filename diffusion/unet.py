"""Small DDPM-style U-Net for 32x32 images.

- sinusoidal timestep embedding -> 2-layer MLP, added inside every residual block
- optional class embedding (num_classes + 1 null token) added to the time embedding
- self-attention at the resolutions listed in `attn_resolutions`
Shapes are static and there is no data-dependent control flow (XLA friendly).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """[B] integer timesteps -> [B, dim] sinusoidal features (sin | cos)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def _norm(ch: int) -> nn.GroupNorm:
    groups = 32 if ch % 32 == 0 else (8 if ch % 8 == 0 else 1)
    return nn.GroupNorm(groups, ch, eps=1e-6)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, temb_ch, dropout):
        super().__init__()
        self.norm1 = _norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.temb_proj = nn.Linear(temb_ch, out_ch)
        self.norm2 = _norm(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return self.skip(x) + h


class AttnBlock(nn.Module):
    def __init__(self, ch, num_heads=4):
        super().__init__()
        self.heads = num_heads if ch % num_heads == 0 else 1
        self.norm = _norm(ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W).unbind(1)
        q, k, v = (z.transpose(-1, -2) for z in (q, k, v))        # [B, heads, HW, d]
        h = F.scaled_dot_product_attention(q, k, v)                # [B, heads, HW, d]
        h = h.transpose(-1, -2).reshape(B, C, H, W)
        return x + self.proj(h)


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class UNet(nn.Module):
    def __init__(self, in_ch=3, base_ch=128, ch_mult=(1, 2, 2), num_res_blocks=2,
                 attn_resolutions=(16,), dropout=0.1, image_size=32, num_classes=None):
        super().__init__()
        self.num_classes = num_classes
        self.null_class = num_classes if num_classes is not None else None
        temb_ch = base_ch * 4
        self.base_ch = base_ch
        self.time_mlp = nn.Sequential(nn.Linear(base_ch, temb_ch), nn.SiLU(), nn.Linear(temb_ch, temb_ch))
        if num_classes is not None:
            self.class_emb = nn.Embedding(num_classes + 1, temb_ch)   # last index = null token

        self.in_conv = nn.Conv2d(in_ch, base_ch, 3, padding=1)
        self.down = nn.ModuleList()
        skip_chs = [base_ch]
        ch, res = base_ch, image_size
        for level, mult in enumerate(ch_mult):
            out_ch = base_ch * mult
            for _ in range(num_res_blocks):
                blocks = nn.ModuleList([ResBlock(ch, out_ch, temb_ch, dropout)])
                ch = out_ch
                if res in attn_resolutions:
                    blocks.append(AttnBlock(ch))
                self.down.append(blocks)
                skip_chs.append(ch)
            if level != len(ch_mult) - 1:
                self.down.append(nn.ModuleList([Downsample(ch)]))
                skip_chs.append(ch)
                res //= 2

        self.mid = nn.ModuleList([ResBlock(ch, ch, temb_ch, dropout), AttnBlock(ch), ResBlock(ch, ch, temb_ch, dropout)])

        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mult))):
            out_ch = base_ch * mult
            for _ in range(num_res_blocks + 1):
                blocks = nn.ModuleList([ResBlock(ch + skip_chs.pop(), out_ch, temb_ch, dropout)])
                ch = out_ch
                if res in attn_resolutions:
                    blocks.append(AttnBlock(ch))
                self.up.append(blocks)
            if level != 0:
                self.up.append(nn.ModuleList([Upsample(ch)]))
                res *= 2
        assert not skip_chs

        self.out_norm = _norm(ch)
        self.out_conv = nn.Conv2d(ch, in_ch, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x, t, y=None):
        if y is not None and self.num_classes is None:
            raise ValueError("model is unconditional but labels were given")
        if y is None and self.num_classes is not None:
            raise ValueError("class-conditional model needs labels (use null_class for unconditional)")
        temb = self.time_mlp(timestep_embedding(t, self.base_ch))
        if y is not None:
            temb = temb + self.class_emb(y)

        h = self.in_conv(x)
        hs = [h]
        for blocks in self.down:
            for b in blocks:
                h = b(h, temb) if isinstance(b, ResBlock) else b(h)
            hs.append(h)
        for b in self.mid:
            h = b(h, temb) if isinstance(b, ResBlock) else b(h)
        for blocks in self.up:
            if isinstance(blocks[0], ResBlock):
                h = torch.cat([h, hs.pop()], dim=1)
            for b in blocks:
                h = b(h, temb) if isinstance(b, ResBlock) else b(h)
        assert not hs
        return self.out_conv(F.silu(self.out_norm(h)))
