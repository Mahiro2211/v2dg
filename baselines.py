"""Competing change detectors behind one interface.

encode(v, rgb) returns the features of date 1 and of date 2, each as a tuple of tensors.
cells(a, b)    compares them and returns 32x32 change logits.
pixels(a, b, rgb) returns the 256x256 logits used for the loss and for evaluation.

Dates are encoded separately, so pairing date 1 of one scene with date 2 of another is
just an index on `b`. That is how cross-scene recombination is added to any of them.
`v` is the cached frozen feature grid, `rgb` the crop scaled to [-1, 1].

The networks are written from the papers and their public settings, not copied:
  CrossAttention  Robust Scene Change Detection, arXiv 2409.16850
  Tuned           LoRA on the attention layers, settings of PeftCD, arXiv 2509.09572
  ChangeViT       arXiv 2406.12847
"""
import contextlib
import math

import torch
from torch import nn
from torch.nn import functional as F

import backbones as B
import state_cd as S


def up(x, size):
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


class Detector(nn.Module):
    exchange = False  # True: random date order in training, for heads that are not symmetric

    def encode(self, v, rgb):
        return (v[:, 0],), (v[:, 1],)

    def pixels(self, a, b, rgb):
        return up(self.cells(a, b)[:, None], rgb.shape[-1])[:, 0]

    def forward(self, v, rgb):
        return self.pixels(*self.encode(v, rgb), rgb)


# ---- the same frozen features, another head ----

class Cosine(Detector):
    """No training. The probability is (1-cos)/2, so only ranking metrics make sense."""
    def cells(self, a, b):
        gap = (1-F.cosine_similarity(a[0], b[0], dim=-1))/2
        return torch.logit(gap.clamp(1e-4, 1-1e-4))


class Probe(Detector):
    """One linear layer on |a-b|."""
    def __init__(self, dim=768):
        super().__init__()
        self.scale, self.fn = math.sqrt(dim), nn.Linear(dim, 1)

    def cells(self, a, b):
        return self.fn((a[0]-b[0]).abs()*self.scale)[..., 0]


class SwapHead(Detector):
    """ChangeHead without the RGB branch, one date order per pass. B_swap of the first round."""
    exchange = True

    def __init__(self, dim=768):
        super().__init__()
        self.scale = math.sqrt(dim)
        self.proj, self.delta = nn.Linear(dim, 32, bias=False), nn.Linear(dim, 32)
        self.decoder = nn.Sequential(nn.Conv2d(98, 48, 3, padding=1), nn.GELU(), nn.Conv2d(48, 1, 1))

    def cells(self, a, b):
        u, w = self.proj(a[0]*self.scale), self.proj(b[0]*self.scale)
        x = torch.cat([self.delta((a[0]-b[0]).abs()*self.scale), (u+w)/2, w-u, torch.zeros_like(u[..., :2])], -1)
        return self.decoder(x.permute(0, 3, 1, 2))[:, 0]


class CrossBlock(nn.Module):
    def __init__(self, dim, drop=.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, 1, dropout=drop, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, 4*dim), nn.ReLU(), nn.Dropout(drop), nn.Linear(4*dim, dim), nn.Dropout(drop))
        self.n1, self.n2, self.drop = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.Dropout(drop)

    def forward(self, x, y):
        x = self.n1(x+self.drop(self.attn(x, y, y, need_weights=False)[0]))
        return self.n2(x+self.mlp(x))


class CrossAttention(Detector):
    """Each date queries the other one, then two convolutions."""
    exchange = True

    def __init__(self, dim=768):
        super().__init__()
        self.ab, self.ba = CrossBlock(dim), CrossBlock(dim)
        self.head = nn.Sequential(nn.Conv2d(2*dim, dim, 3, padding=1), nn.ReLU(), nn.Conv2d(dim, 1, 1))

    def cells(self, a, b):
        side = a[0].shape[1]
        x, y = a[0].flatten(1, 2), b[0].flatten(1, 2)
        z = torch.cat([self.ab(x, y), self.ba(y, x)], -1)
        return self.head(z.transpose(1, 2).unflatten(2, (side, side)))[:, 0]


# ---- the encoder is trained as well ----

def pil_bicubic(x, size):
    """Image.resize as used for the cached features: width first, then height, 8 bit after each."""
    x = ((x+1)*127.5).round()
    for shape in ((x.shape[-2], size), (size, size)):
        x = F.interpolate(x, size=shape, mode="bicubic", antialias=True, align_corners=False).round().clamp(0, 255)
    return x/127.5-1


class ViT(nn.Module):
    """Patch grid of a ViT, computed online from the crop."""
    def __init__(self, vit, size, mean, std, bf16=False):
        super().__init__()
        self.vit, self.size, self.bf16 = vit, size, bf16
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def norm(self, x):
        return ((x+1)/2-self.mean)/self.std

    def forward(self, x):
        if x.shape[-1] != self.size:
            x = pil_bicubic(x, self.size)
        with torch.autocast("cuda", dtype=torch.bfloat16) if self.bf16 else contextlib.nullcontext():
            z = self.vit.forward_features(self.norm(x))[:, self.vit.num_prefix_tokens:]
        side = math.isqrt(z.shape[1])
        return z.float().unflatten(1, (side, side))


class LoRA(nn.Module):
    def __init__(self, base, rank=8, alpha=32):
        super().__init__()
        self.base, self.gain = base, alpha/rank
        self.down, self.up = nn.Linear(base.in_features, rank, bias=False), nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x)+self.up(self.down(x))*self.gain


class Tuned(Detector):
    """LoRA on every qkv layer, followed by the detector of L0. At step 0 it equals L0."""
    def __init__(self, vit, head):
        super().__init__()
        self.vit, self.head = vit, head
        vit.requires_grad_(False)
        for block in vit.vit.blocks:
            block.attn.qkv = LoRA(block.attn.qkv)

    def encode(self, v, rgb):
        z = F.normalize(self.vit(rgb.flatten(0, 1)), dim=-1).unflatten(0, (len(rgb), 2))
        return (z[:, 0],), (z[:, 1],)

    def cells(self, a, b):
        return S.coarse(self.head, torch.stack([a[0], b[0]], 1))[0][:, 0]

    def pixels(self, a, b, rgb):
        return self.head(torch.stack([a[0], b[0]], 1), rgb)


class Inject(nn.Module):
    """ViT tokens query one level of the convolutional branch."""
    def __init__(self, dim, other, heads=8):
        super().__init__()
        self.heads = heads
        self.nx, self.ny, self.nm = nn.LayerNorm(dim), nn.LayerNorm(other), nn.LayerNorm(dim)
        self.q, self.kv, self.out = nn.Linear(dim, dim, bias=False), nn.Linear(other, 2*dim, bias=False), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4*dim), nn.ReLU(), nn.Linear(4*dim, dim))

    def forward(self, x, y):
        def split(t):
            return t.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k, val = self.kv(self.ny(y)).chunk(2, -1)
        z = F.scaled_dot_product_attention(split(self.q(self.nx(x))), split(k), split(val))
        x = x+self.out(z.transpose(1, 2).flatten(2))
        return x+self.mlp(self.nm(x))


class ChangeViT(Detector):
    """A fully fine-tuned ViT plus ResNet-18 details at 1/2, 1/4 and 1/8 of the crop."""
    exchange = True

    def __init__(self, vit, resnet, dim, grid):
        super().__init__()
        self.vit = vit
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)  # no max pooling
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)
        self.levels = nn.ModuleList([resnet.layer1, resnet.layer2, resnet.layer3])
        self.drop = nn.Dropout(.01)
        dims = (64, 128, 256)
        self.inject = nn.ModuleList([Inject(dim, d) for d in dims])
        self.fuse = nn.Conv2d(3*dim, dim, 1, bias=False)
        self.diff = nn.ModuleList([self.difference(d) for d in (*dims, dim)])

        def rise(i, o, twice=True):
            grow = nn.ConvTranspose2d(o, o, 4, 2, 1) if twice else nn.Conv2d(o, o, 3, padding=1)
            return nn.Sequential(nn.Conv2d(i, o, 1, bias=False), grow)
        # A 16x16 ViT grid is doubled to meet the 32x32 level. A 32x32 grid already matches it.
        self.rise = nn.ModuleList([rise(dim, 256, grid == 16), rise(256, 128), rise(128, 64)])
        self.classify = nn.Sequential(nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.Conv2d(64, 1, 3, padding=1, bias=False))
        for conv in (self.fuse, self.classify[1], *(r[0] for r in self.rise)):
            nn.init.kaiming_normal_(conv.weight, nonlinearity="relu")

    @staticmethod
    def difference(d, shrink=4):
        s = d//shrink
        return nn.Sequential(nn.Conv2d(3*d, s, 1, bias=False), nn.BatchNorm2d(s), nn.ReLU(),
                             nn.Conv2d(s, s, 3, padding=1, bias=False), nn.ReLU(),
                             nn.Conv2d(s, s, 3, padding=1, bias=False), nn.ReLU(), nn.Conv2d(s, d, 3, padding=1, bias=False))

    def auto(self):
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.vit.bf16 else contextlib.nullcontext()

    def encode(self, v, rgb):
        x = rgb.flatten(0, 1)
        z = self.vit(x)
        with self.auto():
            maps, h = [], self.stem(((x+1)/2-self.mean)/self.std)
            for i, level in enumerate(self.levels):
                h = level(h) if i else self.drop(level(h))
                maps.append(h)
            side, tokens = z.shape[1], z.flatten(1, 2)
            seen = [f(tokens, m.flatten(2).transpose(1, 2)) for f, m in zip(self.inject, maps)]
            maps.append(self.fuse(torch.cat(seen, -1).transpose(1, 2).unflatten(2, (side, side))))
        pairs = [m.unflatten(0, (len(rgb), 2)) for m in maps]
        return tuple(m[:, 0] for m in pairs), tuple(m[:, 1] for m in pairs)

    def pixels(self, a, b, rgb=None):
        with self.auto():
            c2, c3, c4, c5 = [f(torch.cat([x, y, (x-y).abs()], 1)) for f, x, y in zip(self.diff, a, b)]
            z = c4+self.rise[0](c5)
            z = c2+self.rise[2](c3+self.rise[1](z))
            return self.classify(z)[:, 0].float()

    def cells(self, a, b):
        return F.avg_pool2d(self.pixels(a, b)[:, None], S.PATCH)[:, 0]


# ---- recipes ----

# Published settings where they exist: optimizer, base rate, weight decay, plan (see run_compare.rate).
RECIPES = {
    "cos": None,
    "probe": ("adamw", 2e-3, 1e-3, "const"),    # as L0
    "bswap": ("adamw", 2e-3, 1e-3, "const"),    # as L0
    "xattn": ("adam", 1e-4, 0., "cosine"),      # 10% warm-up, cosine to 0
    "lora": ("adamw", 3e-4, 1e-3, "floor"),     # 20% warm-up, cosine to a tenth. Head: rate of L0
    "cvit_s": ("adam", 2e-4, 1e-4, "poly"),     # official: DINOv2-S, 256 input, 16x16 grid
    "cvit_b": ("adam", 2e-4, 1e-4, "poly"),     # aligned: encoder, input and grid of our detector
    "upper": ("adamw", 2e-3, 1e-3, "const"),    # L0 trained with target labels
}
PLUGGABLE = ("probe", "bswap", "xattn", "lora", "cvit_s", "cvit_b")
NAMES = (*RECIPES, *(f"{k}_mix" for k in PLUGGABLE))


def small_vit(pretrained=True, model_id="vit_small_patch14_dinov2.lvd142m"):
    """The published ChangeViT-S start: patch 16 at 256 input. Patch and position embeddings
    have other shapes in the checkpoint and are left untrained, exactly as in its code."""
    import timm
    net = timm.create_model(model_id, pretrained=False, num_classes=0, img_size=256, patch_size=16)
    if pretrained:
        state = B.load(model_id).state_dict()
        fresh = {"pos_embed", "patch_embed.proj.weight"}
        lost = net.load_state_dict({k: t for k, t in state.items() if k not in fresh}, strict=False)
        assert set(lost.missing_keys) == fresh and not lost.unexpected_keys, lost
    return net


def build(n, name, seed):
    """Everything random is drawn here, after one seed."""
    base = name.removesuffix("_mix")
    if base == "upper":
        return n["create_model"](n["SPEC"], seed)
    torch.manual_seed(seed)
    dim, bf16 = n["DIM"], n["BF16"]
    if base in ("cos", "probe", "bswap", "xattn"):
        net = Cosine() if base == "cos" else dict(probe=Probe, bswap=SwapHead, xattn=CrossAttention)[base](dim)
    else:
        size = 256 if base == "cvit_s" else n["SCALE"]
        raw = small_vit() if base == "cvit_s" else n["fresh_vit"]()
        if n["CHECKPOINT"]:
            raw.set_grad_checkpointing(True)
        vit = ViT(raw, size, raw.pretrained_cfg["mean"], raw.pretrained_cfg["std"], bf16)
        if base == "lora":
            net = Tuned(vit, n["create_model"](n["SPEC"], seed))
        else:
            from torchvision.models import resnet18
            net = ChangeViT(vit, resnet18(weights="IMAGENET1K_V1"), raw.embed_dim, 16 if base == "cvit_s" else n["GRID"])
    return net.to(n["DEVICE"])


@contextlib.contextmanager
def keep_statistics(net):
    """Batch norm must not learn the feature statistics of recombined pairs: they are full of
    changes, and the running averages are what the detector uses on real pairs at test time."""
    norms = [(m, m.momentum) for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    for m, _ in norms:
        m.momentum = 0.
    try:
        yield
    finally:
        for m, momentum in norms:
            m.momentum = momentum


def groups(net, lr, head_lr):
    """LoRA layers at `lr`, the detector on top at the rate of L0. Other methods use one rate."""
    if not isinstance(net, Tuned):
        return [dict(params=[p for p in net.parameters() if p.requires_grad], lr=lr)]
    return [dict(params=[p for p in net.vit.parameters() if p.requires_grad], lr=lr),
            dict(params=list(net.head.parameters()), lr=head_lr)]


def own_state(net):
    """Weights without the frozen encoder, which is reloaded from its own file."""
    frozen = {k for k, p in net.named_parameters() if not p.requires_grad}
    return {k: t for k, t in net.state_dict().items() if k not in frozen}


def load_own(net, state):
    lost = net.load_state_dict(state, strict=False)
    frozen = {k for k, p in net.named_parameters() if not p.requires_grad}
    if set(lost.missing_keys) != frozen or lost.unexpected_keys:
        raise ValueError(f"Checkpoint does not match the model: {lost}")
