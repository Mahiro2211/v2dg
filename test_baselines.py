"""Synthetic checks for baselines.py. Random weights, no images or downloads. Run: python test_baselines.py"""
import types

import numpy as np
import timm
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.models import resnet18

import baselines as M
import run_compare as C
import state_cd as S
from test_state_cd import change_head


def tiny(depth=2, **kwargs):
    kwargs = dict(dict(img_size=448), **kwargs)
    return timm.create_model("vit_base_patch14_reg4_dinov2", pretrained=False, num_classes=0, depth=depth, **kwargs)


def wrap(vit, size):
    return M.ViT(vit, size, (.485, .456, .406), (.229, .224, .225))


def batch(n=2):
    torch.manual_seed(3)
    return F.normalize(torch.randn(n, 2, 32, 32, 768), dim=-1), torch.rand(n, 2, 3, 256, 256)*2-1


def models():
    torch.manual_seed(0)
    aligned = M.ChangeViT(wrap(tiny(), 448), resnet18(weights=None), 768, 32)
    official = M.ChangeViT(wrap(tiny(img_size=256, patch_size=16), 256), resnet18(weights=None), 768, 16)
    return dict(probe=M.Probe(), bswap=M.SwapHead(), xattn=M.CrossAttention(), lora=M.Tuned(wrap(tiny(), 448), change_head()),
                cvit_b=aligned, cvit_s=official)


def test_shapes_and_recombination():
    """Swapping features across scenes must equal encoding the swapped images."""
    v, rgb = batch()
    perm = torch.tensor([1, 0])
    for name, net in models().items():
        net.eval()
        with torch.no_grad():
            a, b = net.encode(v, rgb)
            z, out = net.cells(a, tuple(t[perm] for t in b)), net(v, rgb)
            mixed = net.encode(torch.stack([v[:, 0], v[perm, 1]], 1), torch.stack([rgb[:, 0], rgb[perm, 1]], 1))
            again = net.cells(*mixed)
        assert out.shape == (2, 256, 256) and z.shape == (2, 32, 32), name
        assert torch.allclose(z, again, atol=1e-3), (name, float((z-again).abs().max()))
    assert M.Cosine()(v, rgb).shape == (2, 256, 256)


def test_sizes():
    def count(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert count(M.Probe()) == 769 and count(M.SwapHead()) == 91617
    assert count(M.Tuned(wrap(tiny(12), 448), change_head())) == 114385+12*(768*8+8*2304)
    old, new = change_head(), M.SwapHead()  # same layers as the two-way head, one direction at a time
    new.load_state_dict({k: t for k, t in old.state_dict().items() if not k.startswith("edge")})
    v, rgb = batch()
    with torch.no_grad():
        both = torch.maximum(new.cells(*new.encode(v, rgb)), new.cells(*new.encode(v.flip(1), rgb)))
        assert torch.allclose(both, S.coarse(old, v)[0][:, 0], atol=1e-5)


def test_what_is_trained():
    v, rgb = batch()
    for name, net in models().items():
        for m in (net.vit.vit,) if name == "lora" else ():
            m.set_grad_checkpointing(True)  # gradients must survive a frozen, checkpointed encoder
        net.train()
        (net(v, rgb)**2).mean().backward()
        for k, p in net.named_parameters():
            assert (p.grad is not None) == p.requires_grad, (name, k)
        if name == "lora":
            for block in net.vit.vit.blocks:
                assert block.attn.qkv.up.weight.grad.norm() > 0
            assert not any("base" in k or "patch_embed" in k for k in M.own_state(net))
        if name.startswith("cvit"):
            assert net.vit.vit.patch_embed.proj.weight.grad.norm() > 0
        fresh = models()[name]
        M.load_own(fresh, M.own_state(net))
        assert all(torch.equal(t, fresh.state_dict()[k]) for k, t in M.own_state(net).items())


def test_lora_starts_at_the_frozen_features():
    v, rgb = batch(1)
    torch.manual_seed(5)
    vit = tiny()
    with torch.no_grad():
        before = F.normalize(wrap(vit, 448).eval()(rgb[0]), dim=-1)
        a, b = M.Tuned(wrap(vit, 448), change_head()).eval().encode(v, rgb)
    assert torch.allclose(before, torch.cat([a[0], b[0]]), atol=1e-5)


def test_recombination_leaves_batch_norm_alone():
    v, rgb = batch()
    net = models()["cvit_s"].train()
    a, b = net.encode(v, rgb)

    def stats():
        return [t.clone() for k, t in net.named_buffers() if "running" in k]
    start = stats()
    with M.keep_statistics(net):
        net.cells(a, tuple(t.flip(0) for t in b))
    assert all(torch.equal(x, y) for x, y in zip(start, stats()))
    net.pixels(a, b)
    assert not all(torch.equal(x, y) for x, y in zip(start, stats()))


def test_resize_matches_the_cached_path():
    noise = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)  # worst case
    x = torch.from_numpy(noise).permute(2, 0, 1)[None].float()/127.5-1
    for size in (448, 512):
        want = np.array(Image.fromarray(noise).resize((size, size), Image.Resampling.BICUBIC))
        got = ((M.pil_bicubic(x, size)[0]+1)*127.5).round().permute(1, 2, 0).numpy()
        gap = np.abs(got-want)
        assert gap.max() <= 2 and gap.mean() < .02, (size, gap.max(), gap.mean())  # ties round differently


def test_always_change():
    z = torch.zeros(1, 32, 32, requires_grad=True)
    valid = torch.zeros(1, 32, 32, dtype=torch.bool)
    valid[0, :4] = True
    loss, rate = S.cell_loss(z, torch.zeros(1, 32, 32), valid, .04, always=True)
    loss.backward()
    assert rate == 1 and (z.grad[valid] < 0).all() and not z.grad[~valid].any()


def test_rates():
    for plan in ("const", "poly", "cosine", "floor"):
        f = [C.rate(plan, i, 4000) for i in range(4000)]
        assert 0 < min(f) and max(f) <= 1.0001, plan
    assert C.rate("poly", 0, 4000) < .11 and C.rate("floor", 3999, 4000) < .101 and C.rate("cosine", 3999, 4000) < 1e-3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and isinstance(fn, types.FunctionType):
            fn()
            print("passed", name, flush=True)
