"""Distributional and geometric score profiles with fixed Fourier features."""
import torch
from torch import nn


def interval(intercept, slope, valid):
    """Intersect strict affine inequalities with the convex fusion domain."""
    crossing = -intercept / torch.where(slope != 0, slope, 1)
    lower, left_id = crossing.masked_fill(~(valid & (slope > 0)), -torch.inf).max(1)
    upper, right_id = crossing.masked_fill(~(valid & (slope < 0)), torch.inf).min(1)
    blocked = (valid & (slope == 0) & (intercept <= 0)).any(1)
    return lower, upper, left_id, right_id, blocked

def rff_parameters(device="cpu"):
    generator = torch.Generator().manual_seed(20261202)
    bandwidths = torch.tensor([.5, 1., 2., 4.]).repeat_interleave(16)
    omega = torch.randn(2, 64, generator=generator) / bandwidths
    phase = torch.rand(64, generator=generator) * (2 * torch.pi)
    return omega.to(device), phase.to(device)


@torch.no_grad()
def score_profile(sem, struc, anchor, omega, phase):
    """Build the original DGLP inputs from predictor scores alone."""
    valid = torch.isfinite(sem) & torch.isfinite(struc)
    slope = torch.where(valid, struc - sem, 0.)
    score = ((1 - anchor) * sem + anchor * struc).masked_fill(~valid, -torch.inf)
    top = score.argmax(1, keepdim=True)
    margin = score.gather(1, top) - score
    diff = slope.gather(1, top) - slope
    competes = valid.clone().scatter_(1, top, False)
    unique = ~(competes & (margin == 0)).any(1)
    sl, su, le, re, blocked = interval(margin, diff, competes)
    low = (anchor + sl).clamp(0, 1)
    high = (anchor + su).clamp(0, 1)
    # At anchor ties there is no strict neighborhood around the selected winner.
    low = torch.where(unique & ~blocked, low, anchor)
    high = torch.where(unique & ~blocked, high, anchor)

    # Stable selection makes boundary ties reproducible in candidate index order.
    near = [v.argsort(dim=1, descending=True, stable=True)[:, :15]
            for v in (struc, sem, score)]
    n = sem.shape[1]
    ids = torch.cat((*near, top, torch.where(torch.isfinite(sl) & (sl >= -anchor), le, n)[:, None],
                     torch.where(torch.isfinite(su) & (su <= 1-anchor), re, n)[:, None]), 1)
    ids = ids.sort(1).values
    safe = ids.clamp_max(n-1)
    mask = (ids < n) & valid.gather(1, safe)
    mask[:, 1:] &= ids[:, 1:] != ids[:, :-1]
    tokens = torch.stack([v.gather(1, safe) for v in (struc, sem, margin, diff)], -1)
    tokens = tokens.masked_fill(~mask[..., None], 0.)

    points = torch.stack((struc, sem), -1).masked_fill(~valid[..., None], 0.)
    features = (points @ omega + phase).cos_().masked_fill_(~valid[..., None], 0.)
    global_vec = features.sum(1) * (2 / 64)**.5 / valid.sum(1, keepdim=True)
    return dict(global_vec=global_vec, tokens=tokens, mask=mask, low=low, high=high,
                unique=unique), valid, slope, top

def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, outputs))

class DGLPEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.global_encoder = mlp(64, 32, 32)
        self.tokens = mlp(4, 32, 32)
        self.attention = nn.Sequential(nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1, bias=False))
        self.local_encoder = mlp(32, 32, 32)
        self.representation = nn.Sequential(mlp(64, 64, 64), nn.LayerNorm(64))

    def encode(self, data):
        token = self.tokens(data["tokens"])
        attention = self.attention(token).squeeze(-1).masked_fill(~data["mask"], -torch.inf)
        local = self.local_encoder((token * attention.softmax(1)[..., None]).sum(1))
        return self.representation(torch.cat((self.global_encoder(data["global_vec"]), local), 1))
