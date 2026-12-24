"""U-Net shared by the L1 restorers and the diffusion model (which adds a time embedding)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def time_embedding(t, dim):
    f = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Block(nn.Module):
    def __init__(self, c_in, c_out, t_dim):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.t = nn.Linear(t_dim, c_out) if t_dim else None
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, e=None):
        h = self.c1(F.silu(self.n1(x)))
        if self.t is not None:
            h = h + self.t(e)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, c_in, channels=(64, 128, 256, 256), time=False):
        super().__init__()
        self.t_dim = 256 if time else 0
        if time:
            self.tmlp = nn.Sequential(nn.Linear(self.t_dim, self.t_dim), nn.SiLU(), nn.Linear(self.t_dim, self.t_dim))
        self.inp = nn.Conv2d(c_in, channels[0], 3, padding=1)
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        c = channels[0]
        for co in channels:
            self.down.append(nn.ModuleList([Block(c, co, self.t_dim), Block(co, co, self.t_dim)]))
            c = co
        self.mid = Block(c, c, self.t_dim)
        for co in reversed(channels):
            self.up.append(nn.ModuleList([Block(c + co, co, self.t_dim), Block(co, co, self.t_dim)]))
            c = co
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))

    def forward(self, x, t=None):
        e = self.tmlp(time_embedding(t, self.t_dim)) if self.t_dim else None
        h, skips = self.inp(x), []
        for i, (b1, b2) in enumerate(self.down):
            h = b2(b1(h, e), e)
            skips.append(h)
            if i < len(self.down) - 1:
                h = F.avg_pool2d(h, 2)
        h = self.mid(h, e)
        for i, (b1, b2) in enumerate(self.up):
            if i > 0:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = b2(b1(torch.cat([h, skips.pop()], 1), e), e)
        return self.out(h)
