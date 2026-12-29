"""Latent state from change labels, and cross-scene recombination of dates.

A building-change label says whether two dates share a state: y = [s(a) != s(b)].
One shared linear map s is fitted from y alone. s is only defined up to a global
flip, and every quantity used below is invariant to that flip.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

PATCH, CORE, CONF = 8, .75, 2.


class StateHead(nn.Module):
    """768 weights + 1 bias, applied to each date on its own."""
    def __init__(self, dim=768):
        super().__init__()
        self.scale = math.sqrt(dim)
        self.fn = nn.Linear(dim, 1)
        nn.init.normal_(self.fn.weight, std=.02)  # exactly zero is a saddle point
        nn.init.zeros_(self.fn.bias)

    def forward(self, v):
        return self.fn(v.float()*self.scale)[..., 0]


def xor_logit(u, w):
    """Exact log-odds of s_a != s_b for independent states with log-odds u and w."""
    a, na, b, nb = F.logsigmoid(u), F.logsigmoid(-u), F.logsigmoid(w), F.logsigmoid(-w)
    return torch.logaddexp(a+nb, na+b)-torch.logaddexp(a+b, na+nb)


@torch.no_grad()
def pure_cells(v, y, rng, limit=256):
    """Balanced changed / unchanged cells. Half of the unchanged ones look most different."""
    frac = F.avg_pool2d(y[:, None].float(), PATCH, PATCH)[:, 0]
    safe = F.max_pool2d(frac[:, None], 3, 1, 1)[:, 0] == 0
    a, b = v.unbind(1)
    gap = (1-(a*b).sum(-1)).flatten().float().cpu().numpy()
    pos = (frac >= CORE).flatten().nonzero()[:, 0].cpu().numpy()
    neg = safe.flatten().nonzero()[:, 0].cpu().numpy()
    if not len(pos) or not len(neg):
        return None
    pos = rng.permutation(pos)[:limit]
    neg = neg[(-gap[neg]).argsort(kind="stable")]
    n, cut = len(pos), max(1, len(neg)//10)
    hard = rng.permutation(neg[:cut])[:(n+1)//2]
    rest = rng.permutation(neg[cut:])[:n-len(hard)]
    ids = torch.as_tensor([*pos, *hard, *rest], device=v.device, dtype=torch.long)
    label = (torch.arange(len(ids), device=v.device) < n).float()
    return torch.stack([a.flatten(0, 2)[ids], b.flatten(0, 2)[ids]], 1), label


def state_loss(head, pairs, label):
    z = xor_logit(*head(pairs).unbind(1))
    weight = torch.where(label > 0, .5/label.sum().clamp_min(1), .5/(1-label).sum().clamp_min(1))
    return (F.binary_cross_entropy_with_logits(z, label, reduction="none")*weight).sum()


def coarse(net, v):
    """The 32x32 half of ChangeHead.forward. test_state_cd.py checks that it stays identical."""
    a, b = v.unbind(1)
    k = math.sqrt(v.shape[-1])
    u, w = net.proj(v*k).unbind(1)
    fixed = torch.cat([net.delta((a-b).abs()*k), (u+w)/2], -1)
    diff = w-u
    zero = torch.zeros_like(diff[..., :1])
    x = torch.cat([torch.cat([fixed, s*diff, zero, zero], -1).permute(0, 3, 1, 2) for s in (1, -1)])
    h = net.decoder[1](net.decoder[0](x))
    f, g = h.chunk(2)
    return torch.maximum(*net.decoder[2](h).chunk(2)), (f+g)*.5


def refine(net, rgb, patch):
    size = rgb.shape[-1]
    return (F.interpolate(patch, size=(size, size), mode="bilinear", align_corners=False)+net.edge(rgb, patch))[:, 0]


class Fused(nn.Module):
    """Detector plus the state evidence. +769 parameters at inference. Used by F2 only."""
    def __init__(self, net, head, weight=.5):
        super().__init__()
        self.net, self.head, self.weight = net, head, weight

    def evidence(self, v):
        with torch.no_grad():
            return self.weight*xor_logit(*self.head(v).unbind(1)).clamp(-15, 15)[:, None]

    def forward(self, v, rgb, return_feature=False):
        patch, h = coarse(self.net, v)
        out = refine(self.net, rgb, patch+self.evidence(v))
        return (out, h) if return_feature else out


@torch.no_grad()
def recombine(v, head, tile, perm, conf=CONF):
    """Date 1 of scene i with date 2 of scene perm[i], labelled by whether the states differ.

    Only cells where both states are confident and the source tiles differ are kept.
    """
    u = head(v)
    a, b = u[:, 0], u[perm, 1]
    valid = (a.abs() > conf) & (b.abs() > conf) & (tile != tile[perm])[:, None, None]
    return torch.stack([v[:, 0], v[perm, 1]], 1), ((a > 0) != (b > 0)).float(), valid


def cell_loss(z, label, valid, prior, shuffle=None, always=False):
    """BCE on recombined cells, corrected for their much higher change rate.

    `prior` is the change rate of real source cells. Without the offset the detector
    would learn the recombined rate and gain recall simply by firing more often.
    `shuffle` permutes the labels among valid cells: same rate, no state information.
    `always` calls every recombined cell a change, as image-exchange augmentation does.
    Its rate is 1, so no offset exists and none is applied.
    """
    z, y = z[valid].float(), label[valid]
    if always:
        return F.binary_cross_entropy_with_logits(z, torch.ones_like(z)), 1.
    if shuffle is not None:
        y = y[torch.as_tensor(shuffle.permutation(len(y)), device=y.device)]
    rate = y.mean().clamp(1e-3, 1-1e-3)
    offset = torch.logit(rate)-torch.logit(torch.as_tensor(prior, device=y.device).clamp(1e-4, 1-1e-4))
    return F.binary_cross_entropy_with_logits(z+offset, y), float(rate)


def mix_loss(net, v, head, tile, perm, prior, fused=None, shuffle=None, conf=CONF, always=False):
    mixed, label, valid = recombine(v, head, tile, perm, conf)
    n = int(valid.sum())
    if not n:
        return v.new_zeros(()), dict(cells=0, rate=0.)
    patch, _ = coarse(net, mixed)
    if fused is not None:
        patch = patch+fused.evidence(mixed)
    loss, rate = cell_loss(patch[:, 0], label, valid, prior, shuffle, always)
    return loss, dict(cells=n, rate=rate)
