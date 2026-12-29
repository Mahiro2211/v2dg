"""Synthetic checks for state_cd.py. No images, weights or downloads. Run: python test_state_cd.py"""
import ast
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import state_cd as S
from run import NOTEBOOK


def change_head():
    ns = dict(torch=torch, nn=nn, F=F, math=math, DIM=768, HW=256, SPEC=("two_way", "none", "off", True))
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if cell.get("id") == "local-07":
            tree = ast.parse("".join(cell["source"]))
            tree.body = [x for x in tree.body if getattr(x, "name", "") in ("resize", "EdgeRefiner", "ChangeHead")]
            exec(compile(tree, "local-07", "exec"), ns)
    return ns["ChangeHead"]()


def test_xor():
    u, w = torch.randn(2, 500, dtype=torch.float64)*4
    p, q = u.sigmoid(), w.sigmoid()
    assert torch.allclose(S.xor_logit(u, w), torch.logit(p*(1-q)+q*(1-p)), atol=1e-8)
    assert torch.allclose(S.xor_logit(u, w), S.xor_logit(-u, -w)) and torch.allclose(S.xor_logit(u, w), S.xor_logit(w, u))
    assert torch.isfinite(S.xor_logit(torch.tensor([200., -200.]), torch.tensor([200., 200.]))).all()


def test_state_is_recovered_up_to_a_flip():
    """Six visual states, hidden classes 000111. Unchanged pairs include both classes."""
    torch.manual_seed(0)
    centers, hidden = F.normalize(torch.randn(6, 64), dim=1), torch.tensor([0, 0, 0, 1, 1, 1])
    i, j = torch.randint(6, (2, 4000))
    x = F.normalize(centers[torch.stack([i, j], 1)]+.02*torch.randn(4000, 2, 64), dim=-1)
    y = (hidden[i] != hidden[j]).float()
    signs = set()
    for seed in range(8):
        torch.manual_seed(seed)
        head = S.StateHead(64)
        opt = torch.optim.AdamW(head.parameters(), 1e-2)
        for _ in range(250):
            loss = S.state_loss(head, x, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        s = head(centers) > 0
        assert torch.equal(s, hidden > 0) or torch.equal(s, hidden == 0)
        signs.add(bool(s[0]))
    assert signs == {True, False}, "both global signs should occur"
    # u(a)+u(b) cannot express it: state pairs 00 and 11 are both unchanged.
    z = F.one_hot(i, 6).float()+F.one_hot(j, 6).float()
    fit = torch.linalg.lstsq(torch.cat([z, torch.ones(len(z), 1)], 1), y[:, None]).solution
    pred = torch.cat([z, torch.ones(len(z), 1)], 1)@fit
    assert ((pred[:, 0] > .5).float() == y).float().mean() < .7


def test_detector():
    torch.manual_seed(1)
    net, head = change_head(), S.StateHead()
    nn.init.normal_(net.edge.fuse[-2].weight, std=.1)
    v, rgb = F.normalize(torch.randn(4, 2, 32, 32, 768), dim=-1), torch.randn(4, 2, 3, 256, 256)
    out, h = net(v, rgb, True)
    patch, h2 = S.coarse(net, v)
    assert torch.equal(out, S.refine(net, rgb, patch)) and torch.equal(h, h2)
    assert sum(p.numel() for p in net.parameters()) == 114385 and sum(p.numel() for p in head.parameters()) == 769
    fused = S.Fused(net, head)
    assert torch.allclose(fused(v, rgb), fused(v.flip(1), rgb.flip(1)), atol=1e-5)

    head.fn.weight.data.mul_(20)
    tile, perm = torch.tensor([0, 0, 1, 2]), torch.tensor([1, 2, 3, 0])
    mixed, label, valid = S.recombine(v, head, tile, perm)
    assert torch.equal(mixed[:, 0], v[:, 0]) and torch.equal(mixed[:, 1], v[perm, 1])
    assert not valid[0].any() and valid[1:].any()  # rows 0 and 1 come from one tile
    for p in head.parameters():
        p.data.neg_()
    assert all(torch.equal(a, b) for a, b in zip(S.recombine(v, head, tile, perm)[1:], (label, valid)))

    loss, info = S.mix_loss(net, v, head, tile, perm, .04)
    loss.backward()
    assert info["cells"] == int(valid.sum()) and net.decoder[0].weight.grad.norm() > 0
    assert all(p.grad is None for p in head.parameters())
    assert S.mix_loss(net, v, head, torch.zeros(4), perm, .04)[1]["cells"] == 0

    # Prior correction: a detector without evidence should stay at the source change rate.
    flat = change_head()
    nn.init.zeros_(flat.decoder[2].weight)
    nn.init.constant_(flat.decoder[2].bias, math.log(.04/.96))
    S.mix_loss(flat, v, head, tile, perm, .04)[0].backward()
    assert flat.decoder[2].bias.grad.abs() < 1e-5


def test_cells():
    v = F.normalize(torch.randn(3, 2, 32, 32, 768), dim=-1)
    y = torch.zeros(3, 256, 256)
    assert S.pure_cells(v, y, np.random.default_rng(0)) is None
    y[:, 64:128, 64:128] = 1
    pairs, label = S.pure_cells(v, y, np.random.default_rng(0), 50)
    assert pairs.shape == (100, 2, 768) and label.sum() == 50


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
