"""PACE fusion of frozen predictor scores using distributional and geometric profiles."""
import math
import numpy as np
import torch
from torch import nn
from profiling import DGLPEncoder, rff_parameters, score_profile


class Gate(nn.Module):
    def __init__(self, d, architecture="bounded-mlp"):
        super().__init__()
        self.architecture = architecture
        if architecture in ("linear", "bounded-linear"):
            self.net=nn.Sequential(nn.Linear(d,1))
        elif architecture == "bounded-mlp":
            self.net=nn.Sequential(nn.Linear(d,16),nn.ReLU(),nn.Linear(16,1))
        else:
            raise ValueError(f"unknown architecture: {architecture}")
    def forward(self,x,anchor,radius,bounded=True):
        raw=self.net(x).squeeze(-1)
        return anchor+radius*(torch.tanh(raw) if bounded else raw)

def align_block(k, l):
    """Query-wise z-score alignment; filtered entries are excluded."""
    aligned=[]
    for x in (k,l):
        finite=torch.isfinite(x)
        count=finite.sum(dim=1).clamp_min(1)
        safe=torch.where(finite,x,torch.zeros_like(x))
        mean=safe.sum(dim=1)/count
        var=torch.where(finite,(x-mean[:,None])**2,torch.zeros_like(x)).sum(dim=1)/count
        z=(x-mean[:,None])/torch.sqrt(var.clamp_min(1e-12))[:,None]
        aligned.append(torch.where(finite,z,torch.full_like(z,-torch.inf)))
    return aligned[0],aligned[1]

def ranks(scores, targets):
    target = scores.gather(1, targets[:, None])
    if not torch.isfinite(target).all():
        raise ValueError("Target score is not finite")
    ids = torch.arange(scores.shape[1], device=scores.device)[None, :]
    return (1 + (scores > target).sum(1)
            + ((scores == target) & (ids != targets[:, None])).sum(1))

def filter_block(x, contract, start):
    """Same filter as release, applied by one indexed assignment per block."""
    offsets = contract["filter_offsets"]
    stop = start + len(x)
    lengths = np.diff(offsets[start : stop + 1]).astype(np.int64)
    ids = contract["filter_ids"][int(offsets[start]) : int(offsets[stop])]
    if len(ids):
        rows = np.repeat(np.arange(len(x), dtype=np.int64), lengths)
        x[torch.as_tensor(rows, device=x.device),
          torch.as_tensor(ids, dtype=torch.long, device=x.device)] = -torch.inf


def validate_interval(anchor, radius):
    if not all(math.isfinite(value) for value in (anchor, radius)):
        raise ValueError("Anchor and radius must be finite")
    if radius < 0 or anchor - radius < -1e-12 or anchor + radius > 1 + 1e-12:
        raise ValueError("The bounded interval must lie within [0, 1]")


def fused_scores(semantic, structural, alpha):
    valid = torch.isfinite(semantic) & torch.isfinite(structural)
    safe_semantic = semantic.masked_fill(~valid, 0)
    safe_structural = structural.masked_fill(~valid, 0)
    fused = (1 - alpha) * safe_semantic + alpha * safe_structural
    return fused.masked_fill(~valid, -torch.inf)


def negatives(semantic, structural, target, anchor):
    scores = fused_scores(semantic, structural, anchor)
    scores.scatter_(1, target[:, None], -torch.inf)
    negative = scores.argmax(1, keepdim=True)
    if not torch.isfinite(scores.gather(1, negative)).all():
        raise ValueError("Each training query needs a legal non-target candidate")
    gaps = torch.cat([values.gather(1, target[:, None]) - values.gather(1, negative)
                      for values in (semantic, structural)], dim=1)
    return negative[:, 0], gaps


class PACE(nn.Module):
    def __init__(self, anchor, radius):
        super().__init__()
        validate_interval(anchor, radius)
        self.anchor = float(anchor)
        self.radius = float(radius)
        self.gate = Gate(64, "bounded-mlp")
        self.encoder = DGLPEncoder()
        omega, phase = rff_parameters()
        self.register_buffer("omega", omega)
        self.register_buffer("phase", phase)

    def cache(self, semantic, structural):
        values = score_profile(semantic, structural, self.anchor, self.omega, self.phase)[0]
        return {name: values[name] for name in ("global_vec", "tokens", "mask")}

    def forward(self, cached):
        return self.gate(self.encoder.encode(cached), self.anchor, self.radius, True)


@torch.no_grad()
def predict_scores(model, semantic, structural):
    if semantic.ndim != 2 or semantic.shape != structural.shape:
        raise ValueError("Scores must have equal [queries, candidates] shapes")
    valid_semantic = torch.isfinite(semantic)
    valid_structural = torch.isfinite(structural)
    if not torch.equal(valid_semantic, valid_structural):
        raise ValueError("Both predictors must share the candidate mask")
    if (valid_semantic.sum(1) < 2).any():
        raise ValueError("Each query needs at least two legal candidates")
    model.eval()
    semantic, structural = align_block(semantic, structural)
    alpha = model(model.cache(semantic, structural))
    return fused_scores(semantic, structural, alpha[:, None]), alpha


def load_checkpoint(path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    config = payload["config"]
    if config.get("profile") != "distributional_geometric":
        raise ValueError("This loader requires a distributional/geometric PACE checkpoint")
    model = PACE(config["anchor_alpha"], config["gate_radius"]).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, config
