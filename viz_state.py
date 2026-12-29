"""Figures of the latent state. Every example is chosen by a written rule, never by hand.

    python viz_state.py --run ch_state/full/state_t16_xxxx                    # after run_state.py
    python viz_state.py --run ... --target gz=/data/CD_GZ --concept /data/CLCD
    python viz_state.py --head seed0.pt,seed1.pt                              # state heads only

CD_DATA, CD_DINO and CD_DEVICE have the same meaning as in the notebook. A target needs
{train,val,test}/{A,B,label} with 256 x 256 crops. --concept is a cropland-change set: a second state head is
fitted on its train and val pairs and shown on its test pairs. Its training photos then
differ from those of the building head as well as its labels, so figures 1 and 10 suggest,
but do not isolate, the effect of the labels. For that, give both heads the same photos.
"""
import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from PIL import Image
from torch.nn import functional as F

import state_cd as S
from run import NOTEBOOK

INK, GRAY, LIGHT = "#191919", "#666666", "#e3e6ea"
CHANGE, BUILDING, CROPLAND, REMOVED = "#257de0", "#f47230", "#00b894", "#c2297a"
OTHER = "#f2a600"  # visual change that does not matter to the task
SIGNED = LinearSegmentedColormap.from_list("signed", ["#6a4ce2", "#ececec", BUILDING])
LOOK = LinearSegmentedColormap.from_list("look", ["#ffffff", "#191919"])
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.labelcolor": GRAY,
                     "xtick.color": GRAY, "ytick.color": GRAY, "axes.edgecolor": "#c8ccd1", "axes.linewidth": .8})


# ---------- data ----------
def listing(root, keep=lambda s: True):
    root = Path(root).expanduser()
    rows = [(f"{p}/{f.stem}", f, root/p/"B"/f.name, root/p/"label"/f.name)
            for p in ("train", "val", "test") for f in sorted((root/p/"A").glob("*.png")) if keep(f.stem)]
    if not rows:
        raise SystemExit(f"No {{train,val,test}}/A/*.png under {root}")
    return rows


def encode(rows, device, size=8):
    """Frozen DINOv2 tokens, prepared as in the notebook's encode()."""
    import timm
    net = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=448, num_classes=0,
                            pretrained_cfg_overlay={"file": str(Path(os.environ["CD_DINO"]).expanduser())})
    net = net.eval().requires_grad_(False).to(device)
    mean, std = [torch.tensor(net.pretrained_cfg[k], device=device).view(1, 3, 1, 1) for k in ("mean", "std")]

    def load(row):
        pair = [Image.open(p).convert("RGB") for p in row[1:3]]
        big = [np.array(x.resize((448, 448), Image.Resampling.BICUBIC)) for x in pair]
        return np.stack([np.array(x) for x in pair]), (np.array(Image.open(row[3]).convert("L")) > 0).astype(np.uint8), np.stack(big)

    out = [[], [], []]
    with ThreadPoolExecutor(4) as pool, torch.no_grad():
        for i in range(0, len(rows), size):
            rgb, y, big = map(np.stack, zip(*pool.map(load, rows[i:i+size])))
            x = torch.from_numpy(big).flatten(0, 1).to(device).permute(0, 3, 1, 2).float()/255
            v = F.normalize(net.forward_features((x-mean)/std)[:, net.num_prefix_tokens:].float(), dim=-1)
            for a, b in zip(out, (v.half().cpu().numpy().reshape(-1, 2, 32, 32, 768), rgb, y)):
                a.append(b)
    return dict(zip(("v", "rgb", "y"), map(np.concatenate, out)), k=np.array([r[0] for r in rows]))


def sample(name, rows, count, args):
    """A fixed random sample. The same crops are used whatever the model predicts."""
    pick = sorted(np.random.default_rng(0).permutation(len(rows))[:count])
    cache = Path(args.cache)/f"{name}.npz" if args.cache else None
    if cache and cache.is_file():
        data = dict(np.load(cache))
        if data["k"].tolist() == [rows[i][0] for i in pick]:
            return data
    data = encode([rows[i] for i in pick], args.device)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **data)
    return data


def cells(data):
    """Pure cells: at least 75% changed, or a fully unchanged 3x3 neighbourhood."""
    frac = torch.from_numpy(data["y"].reshape(-1, 32, 8, 32, 8).mean((2, 4)).astype(np.float32))
    return (frac >= S.CORE).numpy(), (F.max_pool2d(frac[:, None], 3, 1, 1)[:, 0] == 0).numpy()


# ---------- state ----------
def make_head(weights):
    head = S.StateHead()
    head.load_state_dict({k: v.cpu() for k, v in weights.items()})
    return head.eval()


@torch.no_grad()
def states(head, data):
    return np.concatenate([head(torch.from_numpy(x).float()).numpy() for x in np.array_split(data["v"], max(1, len(data["v"])//32))])


def fit_head(data, seed=0, steps=1200):
    pos, neg = [torch.from_numpy(data["v"].transpose(0, 2, 3, 1, 4)[m]) for m in cells(data)]  # half precision, StateHead casts
    torch.manual_seed(seed)
    head = S.StateHead()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    label = (torch.arange(512) < 256).float()
    for k in range(steps):
        opt.param_groups[0]["lr"] = 1e-3*(1-k/steps)
        x = torch.cat([pos[torch.randint(len(pos), (256,))], neg[torch.randint(len(neg), (256,))]])
        opt.zero_grad()
        S.state_loss(head, x, label).backward()
        opt.step()
    return head.eval()


def xor(u):
    return S.xor_logit(torch.from_numpy(u[:, 0]), torch.from_numpy(u[:, 1])).numpy()


def gap(data):
    """1 - cosine per cell, computed once."""
    if "gap" not in data:
        data["gap"] = np.concatenate([1-(x[:, 0].astype(np.float32)*x[:, 1]).sum(-1) for x in np.array_split(data["v"], max(1, len(data["v"])//16))])
    return data["gap"]


def scores(value, pos, neg):
    s, t = np.r_[value[pos], value[neg]], np.r_[np.ones(pos.sum(), bool), np.zeros(neg.sum(), bool)]
    t = t[np.argsort(-s, kind="stable")]
    hit = np.cumsum(t)
    ap = (hit/np.arange(1, len(t)+1))[t].mean()
    auc = 1-(np.flatnonzero(t)-np.arange(t.sum())).mean()/(~t).sum()
    return 100*ap, 100*auc


def block(key):
    a, b = key.rsplit("_", 2)[-2:]
    return key.rsplit("_", 2)[0].split("/")[-1], int(a)//8, int(b)//8


def distinct(order, keys, count):
    """Follow the ranking but take one crop per neighbourhood."""
    out, seen = [], set()
    for i in order:
        if block(keys[i]) not in seen:
            seen.add(block(keys[i]))
            out.append(int(i))
        if len(out) == count:
            break
    return out


# ---------- drawing ----------
def up(x):
    return F.interpolate(torch.from_numpy(np.asarray(x, np.float32))[None, None], size=(256, 256), mode="bilinear", align_corners=False)[0, 0].numpy()


def tint(rgb, *layers, strength=.85):
    """Gray photo with coloured areas. A layer is (value in 0..1 on 32x32 or 256x256, colour)."""
    base = (rgb.astype(np.float32)@np.array([.299, .587, .114], np.float32)/255*.6+.4)[..., None].repeat(3, -1)
    for value, color in layers:
        a = strength*(up(value) if value.shape[0] == 32 else value)[..., None]
        base = base*(1-a)+np.array(to_rgb(color))*a
    return base.clip(0, 1)


def grid(rows, cols, size=1.35, right=0., **kw):
    fig, ax = plt.subplots(rows, cols, figsize=(cols*size+right, rows*size), squeeze=False,
                           gridspec_kw=dict(wspace=.04, hspace=.04), **kw)
    for a in ax.flat:
        a.set(xticks=[], yticks=[])
        for s in a.spines.values():
            s.set_visible(False)
    return fig, ax


def save(fig, args, name, note, rule):
    fig.savefig(args.out/f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(args.out/f"{name}.pdf", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    args.log[name] = dict(note, rule=rule)
    print(name, json.dumps(args.log[name], ensure_ascii=False), flush=True)


def heads_row(ax, titles, colors=None):
    for n, (a, t) in enumerate(zip(ax, titles)):
        a.set_title(t, fontsize=9, color=INK, pad=5)
        if colors and colors[n]:
            a.plot([.02, .98], [1.015, 1.015], color=colors[n], lw=2.5, transform=a.transAxes, clip_on=False)


def concept(args, heads, data, other, target):
    """The same photos seen by two states, one learned from each kind of change label."""
    u = {k: states(h[0], data) for k, h in heads.items()}
    share = {k: (x[:, 1] > 0).mean((1, 2)) for k, x in u.items()}
    pick = np.argsort(-np.minimum(share["cropland"], share["building"]), kind="stable")[:5]
    fig, ax = grid(3, 5, right=2.6)
    fig.subplots_adjust(right=.70)
    for c, i in enumerate(pick):
        photo = data["rgb"][i, 1]
        ax[0, c].imshow(photo)
        for r, (k, color) in enumerate((("cropland", CROPLAND), ("building", BUILDING)), 1):
            ax[r, c].imshow(tint(photo, (1/(1+np.exp(-u[k][i, 1])), color)))
    for r, s in enumerate(("Photo", "Learned from\ncropland change", "Learned from\nbuilding change")):
        ax[r, 0].set_ylabel(s, fontsize=9, color=INK, rotation=0, ha="right", va="center", labelpad=8)
    tests = {"cropland\nchange": data, "building\nchange": target}
    runs = [[[scores(xor(states(h, d)), *cells(d))[1] for h in heads[k]] for d in tests.values()] for k in ("cropland", "building")]
    table = np.array([[np.mean(x) for x in row] for row in runs])
    a = fig.add_axes([.80, .16, .19, .50])
    for r in range(2):
        for c in range(2):
            level = max(0., (table[r, c]-50)/50)
            a.add_patch(plt.Rectangle((c+.02, 1-r+.02), .96, .96, color=np.array(to_rgb(CHANGE))*level+(1-level)))
            a.text(c+.5, 1.5-r, f"{table[r, c]:.0f}", ha="center", va="center", fontsize=17, color="white" if level > .55 else INK)
    a.set(xlim=(0, 2), ylim=(0, 2), xticks=[.5, 1.5], yticks=[1.5, .5])
    a.set_xticklabels(tests, fontsize=8.5)
    a.set_yticklabels(["cropland", "building"], fontsize=8.5)
    a.tick_params(length=0)
    a.set_title(f"AUC by test label, mean of {len(runs[0][0])} seeds\n(chance = 50)", fontsize=9, pad=6)
    a.set_ylabel("trained on", fontsize=8.5, labelpad=2)
    for s in a.spines.values():
        s.set_visible(False)
    save(fig, args, "1_concept", dict(crops=data["k"][pick].tolist(), auc=[[np.round(x, 1).tolist() for x in row] for row in runs], fit_pairs=len(other["k"]), test_pairs=len(data["k"])),
         "test photos with the largest min(cropland share, building share)")


def direction(args, u, data, name):
    """The labels only say 'changed'. The two states also say which way."""
    y, look, p = cells(data)[0], gap(data), 1/(1+np.exp(-u))
    built, gone = [(u[:, a] < 0) & (u[:, b] > 0) for a, b in ((0, 1), (1, 0))]
    first = distinct(np.argsort(-(gone & y).sum((1, 2)), kind="stable"), data["k"], 2)
    pool = [i for i in np.random.default_rng(1).permutation(np.flatnonzero((built & y).mean((1, 2)) > .05)) if i not in first]
    pick = first+distinct(pool, data["k"], 3)
    fig, ax = grid(len(pick), 7)
    for r, i in enumerate(pick):
        a, b = data["rgb"][i]
        ax[r, 0].imshow(a), ax[r, 1].imshow(b), ax[r, 2].imshow(data["y"][i], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax[r, 3].imshow(up(look[i]), cmap=LOOK, vmin=0, vmax=.9)
        ax[r, 4].imshow(tint(a, (p[i, 0], BUILDING))), ax[r, 5].imshow(tint(b, (p[i, 1], BUILDING)))
        ax[r, 6].imshow(tint(b, ((1-p[i, 0])*p[i, 1], CHANGE), (p[i, 0]*(1-p[i, 1]), REMOVED)))
    heads_row(ax[0], ("Date 1", "Date 2", "Change label", "Appearance gap\n(dark = large)", "State, date 1", "State, date 2", "Direction"),
              (None,)*4+(BUILDING, BUILDING, None))
    for x, s, color in ((.0, "built", CHANGE), (.5, "removed", REMOVED)):
        ax[-1, 6].add_patch(plt.Rectangle((x+.02, -.12), .08, .08, color=color, transform=ax[-1, 6].transAxes, clip_on=False))
        ax[-1, 6].text(x+.13, -.08, s, transform=ax[-1, 6].transAxes, fontsize=8, va="center")
    save(fig, args, "2_direction", dict(target=name, crops=data["k"][pick].tolist(), changed_cells=int(y.sum()), built=int((built & y).sum()),
         removed=int((gone & y).sum()), building_on_both_dates=int(((u > 0).all(1) & y).sum())),
         "2 crops with the most removed cells, then 3 random crops with more than 5% built cells")


def matrix(args, u, data):
    """Recombination as used in training: five source scenes and the labels their states imply."""
    sure, share = (np.abs(u) > S.CONF).mean((1, 2, 3)), (u > 0).mean((2, 3))
    tiles = [k.rsplit("_", 2)[0]+"_0_0" for k in data["k"]]  # training never mixes a tile with itself
    pool = distinct(np.argsort(-sure*(share*(1-share)).sum(1), kind="stable"), tiles, 40)
    look = data["v"][pool].astype(np.float32).mean((1, 2, 3))
    look /= np.linalg.norm(look, axis=1, keepdims=True)
    order = [0]
    while len(order) < min(5, len(pool)):  # next, the scene least like those already taken
        order.append(int(np.argmin((look@look[order].T).max(1))))
    pick = [pool[i] for i in order]
    fig, ax = grid(6, 6, 1.3)
    ax[0, 0].axis("off")
    ax[0, 0].text(.95, .62, "date 2 →", ha="right", fontsize=9), ax[0, 0].text(.95, .12, "date 1 ↓", ha="right", fontsize=9)
    rates = []
    for r, i in enumerate(pick):
        ax[r+1, 0].imshow(data["rgb"][i, 0]), ax[0, r+1].imshow(data["rgb"][i, 1])
        for c, j in enumerate(pick):
            a, b = u[i, 0], u[j, 1]
            known = (np.abs(a) > S.CONF) & (np.abs(b) > S.CONF)
            label = np.ones((32, 32, 3))
            label[known] = to_rgb(LIGHT)
            label[known & ((a > 0) != (b > 0))] = to_rgb(CHANGE)
            ax[r+1, c+1].imshow(label, interpolation="nearest", extent=(0, 256, 256, 0))
            for s in ax[r+1, c+1].spines.values():
                s.set(visible=True, color="#c8ccd1", linewidth=.6)
            if i == j:
                if data["y"][i].any():
                    ax[r+1, c+1].contour(np.arange(256)+.5, np.arange(256)+.5, data["y"][i], [.5], colors=INK, linewidths=1.1)
            elif known.any():
                rates.append(((a > 0) != (b > 0))[known].mean())
    for x, s, color in ((1.0, "change", CHANGE), (1.9, "no change", LIGHT), (3.05, "state unsure, not used", "#ffffff")):
        ax[-1, 1].add_patch(plt.Rectangle((x-1, -.17), .09, .09, facecolor=color, edgecolor="#c8ccd1", lw=.6, transform=ax[-1, 1].transAxes, clip_on=False))
        ax[-1, 1].text(x-.86, -.125, s, transform=ax[-1, 1].transAxes, fontsize=8.5, va="center")
    ax[-1, 1].plot([3.87, 3.97], [-.125, -.125], color=INK, lw=1.2, transform=ax[-1, 1].transAxes, clip_on=False)
    ax[-1, 1].text(4.01, -.125, "true label", transform=ax[-1, 1].transAxes, fontsize=8.5, va="center")
    save(fig, args, "3_recombination", dict(source="LEVIR train", crops=data["k"][pick].tolist(), mixed_change_rate=round(float(np.mean(rates)), 3) if rates else None),
         "from the 40 source tiles with the most confident and mixed states, 5 that look least alike. The diagonal is the real pair")


def plane(args, u, data, name):
    """Appearance mixes changed and unchanged cells. The state plane separates them by quadrant."""
    pos, neg = cells(data)
    look, rng = gap(data), np.random.default_rng(0)
    ap = scores(look, pos, neg)[0], scores(xor(u), pos, neg)[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.9), gridspec_kw=dict(width_ratios=(1, 1.05), wspace=.28))
    bins = np.linspace(0, 1.1, 45)
    a.hist(look[neg], bins, density=True, color="#b4b9bf", label="unchanged")
    a.hist(look[pos], bins, density=True, histtype="step", color=CHANGE, lw=2, label="changed")
    a.set(xlabel="appearance gap, 1 − cosine", ylabel="density of cells")
    a.set_title(f"Appearance   AP {ap[0]:.0f}", loc="left", fontsize=11)
    a.legend(frameon=False, fontsize=9)
    a.spines[["top", "right"]].set_visible(False)
    q = u.transpose(0, 2, 3, 1)
    for m, color, size, count in ((neg, "#b4b9bf", 5, 2500), (pos, CHANGE, 7, 1200)):
        x = q[m]
        x = x[rng.permutation(len(x))[:count]]
        b.scatter(*x.T, s=size, color=color, alpha=.55, lw=0, rasterized=True)
    lim = float(np.quantile(np.abs(u), .995))
    b.axhline(0, color=INK, lw=.8), b.axvline(0, color=INK, lw=.8)
    b.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="state of date 1", ylabel="state of date 2", aspect="equal")
    for x, y, s, h in ((-.95, .95, "built", "left"), (.95, .95, "stays building", "right"), (-.95, -.95, "stays empty", "left"), (.95, -.95, "removed", "right")):
        b.text(x*lim, y*lim, s, ha=h, va="top" if y > 0 else "bottom", fontsize=9, bbox=dict(facecolor="white", edgecolor="none", alpha=.8, pad=1.5))
    b.set_title(f"Learned state   AP {ap[1]:.0f}", loc="left", fontsize=11)
    b.spines[["top", "right"]].set_visible(False)
    save(fig, args, "4_state_plane", dict(target=name, AP_appearance=round(ap[0], 1), AP_state=round(ap[1], 1), changed=int(pos.sum()), unchanged=int(neg.sum())),
         "all pure cells for AP and histograms, 2500 unchanged and 1200 changed random cells as points")


def shortcut(args, u, data, name):
    """Unchanged places that look very different, followed by the worst mistakes of the state."""
    look, wrong = gap(data).mean((1, 2)), ((u[:, 0] > 0) != (u[:, 1] > 0)).mean((1, 2))
    still = np.flatnonzero(~data["y"].any((1, 2)))
    best = distinct(still[np.argsort(-look[still], kind="stable")], data["k"], 4)
    worst = distinct([i for i in still[np.argsort(-wrong[still], kind="stable")] if i not in best], data["k"], 2)
    fig, ax = grid(4, 6)
    p = 1/(1+np.exp(-xor(u)))
    for c, i in enumerate(best+worst):
        a, b = data["rgb"][i]
        ax[0, c].imshow(a), ax[1, c].imshow(b)
        ax[2, c].imshow(up(gap(data)[i]), cmap=LOOK, vmin=0, vmax=.9)
        ax[3, c].imshow(tint(b, (p[i], CHANGE)))
    for r, s in enumerate(("Date 1", "Date 2", "Appearance gap\n(dark = large)", "State change")):
        ax[r, 0].set_ylabel(s, fontsize=9, color=INK, rotation=0, ha="right", va="center", labelpad=8)
    for a, b, s in ((0, len(best)-1, "No change, largest appearance gap"), (len(best), 5, "No change, worst state errors")):
        ax[0, a].plot([.02, b-a+1.0+.04*(b-a)], [1.06, 1.06], color="#c8ccd1", lw=1, transform=ax[0, a].transAxes, clip_on=False)
        ax[0, a].text(.02, 1.1, s, transform=ax[0, a].transAxes, fontsize=9)
    save(fig, args, "5_shortcut", dict(target=name, crops=data["k"][best+worst].tolist(), false_change_rate_unchanged=round(float(wrong[still].mean()), 3)),
         "4 unchanged crops with the largest mean appearance gap, then 2 with the most false state change")


def flip(args, pair, data, name):
    """Two seeds disagree on the sign of the state and agree on the change."""
    maps = [states(h, data) for h in pair]
    y = cells(data)[0].mean((1, 2))
    pick = distinct(np.random.default_rng(2).permutation(np.flatnonzero((y > .1) & (y < .5))), data["k"], 3)
    fig, ax = grid(len(pick), 8)
    for r, i in enumerate(pick):
        ax[r, 0].imshow(data["rgb"][i, 0]), ax[r, 1].imshow(data["rgb"][i, 1])
        for n, m in enumerate(maps):
            for t in (0, 1):
                ax[r, 2+3*n+t].imshow(up(m[i, t]), cmap=SIGNED, vmin=-8, vmax=8)
            ax[r, 4+3*n].imshow(tint(data["rgb"][i, 1], (1/(1+np.exp(-xor(m[i:i+1])[0])), CHANGE)))
    heads_row(ax[0], ("Date 1", "Date 2")+("s, date 1", "s, date 2", "Change")*2)
    for n, s in enumerate(("Seed A", "Seed B")):
        ax[0, 2+3*n].plot([.02, 3.06], [1.24, 1.24], color="#c8ccd1", lw=1, transform=ax[0, 2+3*n].transAxes, clip_on=False)
        ax[0, 2+3*n].text(.02, 1.28, s, transform=ax[0, 2+3*n].transAxes, fontsize=9)
    for x, t, color in ((.0, "s > 0", BUILDING), (.45, "s < 0", "#6a4ce2")):
        ax[-1, 2].add_patch(plt.Rectangle((x+.02, -.12), .08, .08, color=color, transform=ax[-1, 2].transAxes, clip_on=False))
        ax[-1, 2].text(x+.13, -.08, t, transform=ax[-1, 2].transAxes, fontsize=8, va="center")
    e = [xor(m) for m in maps]
    save(fig, args, "6_flip", dict(target=name, crops=data["k"][pick].tolist(), state_correlation=round(float(np.corrcoef(maps[0].ravel(), maps[1].ravel())[0, 1]), 3),
         change_correlation=round(float(np.corrcoef(e[0].ravel(), e[1].ravel())[0, 1]), 3)), "3 random crops with 10% to 50% changed cells")


def split(u, data):
    """Visual change per cell and its two parts. The state decides what is relevant; the parts add up to the whole."""
    lo, hi = np.quantile(gap(data), (.5, .95))  # half of all cells count as no more than sensor and season noise
    whole, p = ((gap(data)-lo)/(hi-lo)).clip(0, 1), 1/(1+np.exp(-xor(u)))
    return whole, whole*p, whole*(1-p)


def relevance(args, u, data, name):
    """One visual change, split into the part that matters to the task and the part that does not."""
    (whole, yes, no), (pos, neg) = split(u, data), cells(data)
    busy = np.flatnonzero((pos.mean((1, 2)) > .05) & (((whole > .5) & neg).mean((1, 2)) > .2))
    pick = distinct(np.random.default_rng(3).permutation(busy), data["k"], 4)
    pick += distinct([i for i in np.argsort(-(yes*neg).sum((1, 2)), kind="stable") if i not in pick], data["k"], 1)
    fig, ax = grid(len(pick), 6)
    for r, i in enumerate(pick):
        a, b = data["rgb"][i]
        ax[r, 0].imshow(a), ax[r, 1].imshow(b), ax[r, 2].imshow(data["y"][i], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax[r, 3].imshow(up(whole[i]), cmap=LOOK, vmin=0, vmax=1)
        ax[r, 4].imshow(tint(b, (yes[i], CHANGE))), ax[r, 5].imshow(tint(b, (no[i], OTHER)))
    heads_row(ax[0], ("Date 1", "Date 2", "Building\nchange label", "All visual change\n(dark = large)", "Relevant\nto the task", "Irrelevant\nto the task"), (None,)*4+(CHANGE, OTHER))
    ax[-1, 0].set_ylabel("worst case", fontsize=9, color=INK)
    save(fig, args, "8_relevance", dict(target=name, crops=data["k"][pick].tolist(), eligible=len(busy)),
         "4 random crops with more than 5% labelled change and more than 20% strong unlabelled visual change, then the crop with the most wrongly relevant change")


def kmeans(x, k, seed=0, steps=40):
    gen = torch.Generator().manual_seed(seed)
    c = x[torch.randint(len(x), (1,), generator=gen)]
    while len(c) < k:  # k-means++ seeding
        c = torch.cat([c, x[torch.multinomial(torch.cdist(x, c).min(1).values**2, 1, generator=gen)]])
    for _ in range(steps):
        lab = torch.cdist(x, c).argmin(1)
        c = torch.stack([x[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
    return torch.cdist(x, c).min(1)


def atlas(args, u, data, name, k=5, shown=3):
    """Which kinds of change fall on each side. Clusters of (date 1, date 2) token pairs, without any label."""
    frac = data["y"].reshape(-1, 32, 8, 32, 8).mean((2, 4))
    strong, sure = gap(data) >= np.quantile(gap(data), .8), (np.abs(u) > S.CONF).all(1)
    differ = (u[:, 0] > 0) != (u[:, 1] > 0)
    fig, ax = plt.subplots(k, 2*shown+1, figsize=(11.2, k*1.06), squeeze=False,
                           gridspec_kw=dict(width_ratios=[1]*shown+[.12]+[1]*shown, wspace=.05, hspace=.30))
    for a in ax.flat:
        a.axis("off")
    note = {}
    for n, (title, m, color) in enumerate((("Relevant to the task", differ, CHANGE), ("Irrelevant to the task", ~differ, OTHER))):
        idx = np.argwhere(strong & sure & m)
        idx = idx[(idx[:, 1:] >= 4).all(1) & (idx[:, 1:] <= 27).all(1)]  # the 64-pixel window must fit
        idx = idx[np.random.default_rng(0).permutation(len(idx))[:8000]]
        if len(idx) < 50*k:  # a weak state head is rarely confident
            print(f"9_atlas: only {len(idx)} confident cells are {title.lower()}, side left empty")
            continue
        i, r, c = idx.T
        x = torch.from_numpy(np.concatenate([data["v"][i, t, r, c] for t in (0, 1)], 1).astype(np.float32))
        torch.manual_seed(0)
        x = x-x.mean(0)
        dist, lab = kmeans(x@torch.pca_lowrank(x, 32, center=False)[2], k)
        rows = []
        for q, j in enumerate(torch.bincount(lab, minlength=k).argsort(descending=True).tolist()):
            mine = np.flatnonzero((lab == j).numpy())
            near = mine[np.argsort(dist.numpy()[mine], kind="stable")]
            seen, best = set(), []
            for e in near:  # nearest to the centre, one per neighbourhood
                if block(data["k"][i[e]]) not in seen and len(best) < shown:
                    seen.add(block(data["k"][i[e]])), best.append(e)
            rows.append(dict(share=round(100*len(mine)/len(idx)), labelled=round(100*float((frac[i, r, c][mine] >= .5).mean()))))
            for z, e in enumerate(best):
                y0, x0 = 8*r[e]-28, 8*c[e]-28
                a, b = [data["rgb"][i[e], t, y0:y0+64, x0:x0+64] for t in (0, 1)]
                ax[q, n*(shown+1)+z].imshow(np.concatenate([a, np.full((64, 2, 3), 255, np.uint8), b], 1))
            ax[q, n*(shown+1)].text(0, 1.04, f"{rows[-1]['share']}% of these cells, {rows[-1]['labelled']}% labelled as change", transform=ax[q, n*(shown+1)].transAxes, fontsize=8, color=GRAY, va="bottom")
        head = ax[0, n*(shown+1)]
        head.plot([0, shown+.05*(shown-1)], [1.27, 1.27], color=color, lw=2.5, transform=head.transAxes, clip_on=False)
        head.text(0, 1.33, f"{title}   (each pair: date 1, date 2)", transform=head.transAxes, fontsize=10, va="bottom")
        note[title] = rows
    save(fig, args, "9_atlas", dict(target=name, clusters=note),
         f"the 20% of cells with the largest appearance gap and confident states, {k} k-means clusters per side, the {shown} members nearest to each centre")


def tasks(args, heads, data):
    """The same change under two tasks. What one task needs, the other should ignore."""
    parts = {k: split(states(h, data), data) for k, h in heads.items()}
    yes, neg = {k: v[1] for k, v in parts.items()}, cells(data)[1]
    differ = np.abs(yes["building"]-yes["cropland"]).mean((1, 2))
    pick = np.argsort(-differ, kind="stable")[:4].tolist()
    pick += [i for i in np.argsort(-(yes["cropland"]*neg).sum((1, 2)), kind="stable").tolist() if i not in pick][:1]
    fig, ax = grid(len(pick), 8)
    for r, i in enumerate(pick):
        a, b = data["rgb"][i]
        ax[r, 0].imshow(a), ax[r, 1].imshow(b), ax[r, 2].imshow(data["y"][i], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax[r, 3].imshow(up(parts["building"][0][i]), cmap=LOOK, vmin=0, vmax=1)
        for n, k in enumerate(("building", "cropland")):
            for t, color in ((1, CHANGE), (2, OTHER)):
                ax[r, 3+2*n+t].imshow(tint(b, (parts[k][t][i], color)))
    heads_row(ax[0], ("Date 1", "Date 2", "Cropland\nchange label", "All visual change\n(dark = large)")+("Relevant", "Irrelevant")*2, (None,)*4+(CHANGE, OTHER)*2)
    for n, s in enumerate(("Task: building change", "Task: cropland change")):
        a = ax[0, 4+2*n]
        a.plot([.02, 2.02], [1.24, 1.24], color="#c8ccd1", lw=1, transform=a.transAxes, clip_on=False)
        a.text(.02, 1.28, s, transform=a.transAxes, fontsize=9)
    ax[-1, 0].set_ylabel("worst case", fontsize=9, color=INK)
    save(fig, args, "10_two_tasks", dict(crops=data["k"][pick].tolist(), mean_difference=np.round(differ[pick], 2).tolist(), all_pairs=float(np.round(differ.mean(), 2))),
         "the 4 test pairs on which the two tasks differ most, then the pair with the most change wrongly relevant to cropland")


def evidence(args, heads, data, name):
    """How well the split agrees with the labels, averaged over seeds. Labels are used only to score."""
    pos, neg = cells(data)
    strong = gap(data) >= np.quantile(gap(data)[pos], .2)
    differ = [(u[:, 0] > 0) != (u[:, 1] > 0) for u in (states(h, data) for h in heads)]
    sort = np.array([[100*d[strong & m].mean() for m in (pos, neg)] for d in differ])
    pure = np.array([100*(d & strong & pos).sum()/(d & strong & (pos | neg)).sum() for d in differ])
    base = 100*(strong & pos).sum()/(strong & (pos | neg)).sum()
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 2.1), gridspec_kw=dict(width_ratios=(1.3, 1), wspace=.62))
    for y, rate in enumerate(sort.mean(0)):
        for left, width, color, ink in ((0, rate, CHANGE, "white"), (rate, 100-rate, OTHER, INK)):
            a.barh(-y, width, .56, left=left, color=color, edgecolor="white", lw=2)
            a.text(left+width/2, -y, f"{width:.0f}%", ha="center", va="center", fontsize=11 if width > 15 else 8.5 if width > 8 else 7, color=ink)
    a.set(yticks=[0, -1], ylim=(-1.75, .42))
    a.set_yticklabels([f"Labelled as change\n{(strong & pos).sum():,} cells", f"Labelled as no change\n{(strong & neg).sum():,} cells"], color=INK)
    a.set_title("Strong visual change, sorted by the state", loc="left", fontsize=10)
    for x, s, color in ((0, "relevant to the task", CHANGE), (48, "irrelevant to the task", OTHER)):
        a.add_patch(plt.Rectangle((x, -1.68), 3, .2, color=color)), a.text(x+4.5, -1.58, s, fontsize=8.5, va="center")
    for y, (v, color) in enumerate(((base, "#b4b9bf"), (pure.mean(), CHANGE))):
        b.barh(-y, v, .56, color=color), b.text(v+1.5, -y, f"{v:.0f}%", va="center", fontsize=11)
    b.set(yticks=[0, -1], ylim=(-1.75, .42))
    b.set_yticklabels(["All strong\nvisual change", "Relevant part\nonly"], color=INK)
    b.set_title("Share that is labelled as change", loc="left", fontsize=10)
    for x in (a, b):
        x.set(xticks=[], xlim=(0, 100))
        x.tick_params(length=0)
        x.spines[:].set_visible(False)
    save(fig, args, "11_evidence", dict(target=name, seeds=len(heads), relevant_percent_labelled_unlabelled=sort.round(1).tolist(),
         labelled_percent_all=round(float(base), 1), labelled_percent_relevant=pure.round(1).tolist()), "all pure cells. Strong means above the appearance gap that 80% of labelled changes exceed")


@torch.no_grad()
def detect(run, seed, data, names, device):
    """Change masks of the saved detectors at probability 0.5."""
    scope = dict(nn=torch.nn, F=F, math=math, torch=torch, HW=256, DIM=768, DEVICE=device, SPEC=("two_way", "none", "off", True))
    source = next("".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c.get("id") == "local-07")
    exec(compile(source, "local-07", "exec"), scope)
    pred = []
    for k in names:
        net = scope["ChangeHead"]().to(device).eval()
        net.load_state_dict(torch.load(run/f"seed_{seed}"/f"{k}_best.pt", map_location="cpu", weights_only=True)["state"])
        z = [net(torch.from_numpy(data["v"][i:i+16]).float().to(device),
                 torch.from_numpy(data["rgb"][i:i+16]).float().to(device).permute(0, 1, 4, 2, 3)/127.5-1).cpu().numpy() >= 0
             for i in range(0, len(data["v"]), 16)]
        pred.append(np.concatenate(z))
    return pred


def compare(args, run, seed, data, name, names=("L2", "M2")):
    """Detector errors, including the crops where the new branch is worse."""
    pred, y = detect(run, seed, data, names, args.device), data["y"] > 0
    f1 = [200*(p & y).sum((1, 2))/np.maximum(1, p.sum((1, 2))+y.sum((1, 2))) for p in pred]
    busy = np.flatnonzero(y.mean((1, 2)) > .02)
    order = busy[np.argsort(-(f1[1]-f1[0])[busy], kind="stable")]
    mid = len(order)//2
    pick = [*order[:2], *order[mid-1:mid+1], *order[-2:]]
    fig, ax = grid(5, 6)
    for c, i in enumerate(pick):
        ax[0, c].imshow(data["rgb"][i, 0]), ax[1, c].imshow(data["rgb"][i, 1])
        ax[2, c].imshow(y[i], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        for r, p in enumerate(pred, 3):
            ax[r, c].imshow(tint(data["rgb"][i, 1], *[(m[i].astype(np.float32), q) for m, q in ((p & y, CHANGE), (p & ~y, BUILDING), (~p & y, REMOVED))]))
            ax[r, c].text(.04, .05, f"{f1[r-3][i]:.0f}", transform=ax[r, c].transAxes, fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    for r, s in enumerate(("Date 1", "Date 2", "Change label", *names)):
        ax[r, 0].set_ylabel(s, fontsize=9, color=INK, rotation=0, ha="right", va="center", labelpad=8)
    for a, s in ((0, "Largest gain"), (2, "Median"), (4, "Largest loss")):
        ax[0, a].set_title(s, loc="left", fontsize=9)
    for x, s, color in ((0, "hit", CHANGE), (.6, "false alarm", BUILDING), (1.6, "miss", REMOVED)):
        ax[-1, 0].add_patch(plt.Rectangle((x+.02, -.15), .08, .08, color=color, transform=ax[-1, 0].transAxes, clip_on=False))
        ax[-1, 0].text(x+.14, -.11, s, transform=ax[-1, 0].transAxes, fontsize=8.5, va="center")
    save(fig, args, "7_detector", dict(target=name, models=names, crops=data["k"][pick].tolist(), F1_per_crop=[f[pick].round(1).tolist() for f in f1],
         better=int((f1[1] > f1[0])[busy].sum()), worse=int((f1[1] < f1[0])[busy].sum())),
         "crops with more than 2% change ranked by the per-crop F1 difference: top 2, middle 2, bottom 2")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path), p.add_argument("--seed", type=int, default=0), p.add_argument("--head")
    p.add_argument("--target", default="whu"), p.add_argument("--concept"), p.add_argument("--count", type=int, default=480)
    p.add_argument("--cache", help="keep the sampled tokens here, about 3 MB per pair"), p.add_argument("--out", type=Path)
    args = p.parse_args()
    if bool(args.run) == bool(args.head):
        p.error("Give either --run or --head")
    pick = os.getenv("CD_DEVICE", "auto")
    args.device = torch.device(pick if pick != "auto" else "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    args.out = args.out or (args.run or Path("."))/"figures"
    args.out.mkdir(parents=True, exist_ok=True)
    args.log = {}
    if args.run:
        files = {int(f.parent.name.split("_")[1]): f for f in sorted(args.run.glob("seed_*/state_last.pt"))}
        weights = {s: torch.load(f, map_location="cpu", weights_only=True)["head"]["model"] for s, f in files.items()}
    else:
        weights = {s: torch.load(f, map_location="cpu", weights_only=True) for s, f in enumerate(args.head.split(","))}
    if args.seed not in weights:
        raise SystemExit(f"No state head for seed {args.seed}. Found {sorted(weights)}")
    heads = {s: make_head(w) for s, w in weights.items()}

    name, _, root = args.target.partition("=")
    rows = listing(root) if root else listing(Path(os.getenv("CD_DATA", "./data"))/"WHU", lambda s: s.startswith("test_"))
    data = sample(name, rows, args.count, args)
    # The sign of a state is arbitrary. For colours only: buildings are the rarer state.
    signs = {s: -1 if np.median(states(h, data)) > 0 else 1 for s, h in heads.items()}
    head = make_head({k: v*signs[args.seed] for k, v in weights[args.seed].items()})
    u = states(head, data)
    source = sample("source", listing(Path(os.getenv("CD_DATA", "./data"))/"LEVIR_CD", lambda s: s.startswith("train_train_")), min(240, args.count), args)
    matrix(args, states(head, source), source)
    direction(args, u, data, name), plane(args, u, data, name), shortcut(args, u, data, name)
    relevance(args, u, data, name), atlas(args, u, data, name), evidence(args, list(heads.values()), data, name)
    other = [s for s in heads if signs[s] != signs[args.seed]]
    if other:
        flip(args, (heads[args.seed], heads[other[0]]), data, name)
    else:
        print("6_flip skipped: all seeds found the same sign")
    if args.concept:
        full = sample("concept", listing(args.concept), 10**9, args)
        test = np.array([k.startswith("test/") for k in full["k"]])
        train, held = [{k: x[m] for k, x in full.items()} for m in (~test, test)]
        crops = [fit_head(train, s) for s in range(len(heads))]
        if np.median(states(crops[0], train)) < 0:  # cropland is the more common state in a cropland set
            crops[0] = make_head({k: -v for k, v in crops[0].state_dict().items()})
        tasks(args, dict(cropland=crops[0], building=head), held)
        concept(args, dict(cropland=crops, building=[head]+[h for s, h in heads.items() if s != args.seed]), held, train, data)
    if args.run and all((args.run/f"seed_{args.seed}"/f"{k}_best.pt").is_file() for k in ("L2", "M2")):
        compare(args, args.run, args.seed, data, name)
    (args.out/"figures.json").write_text(json.dumps(args.log, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
