"""Same photos, different change labels: does the learned state follow the label?

    CD_DINO=/path/dinov2_vitb14_reg4.safetensors python label_swap.py --second /data/SECOND
    ... python label_swap.py --bandon /data/BANDON --crops 8
    --pairs 16   few labelled pairs        --seeds 0,1,2,3,4        --out ch_state/label_swap/second

SECOND: {train,test}/{im1,im2,label1,label2} with the original RGB labels. Without a test
folder the last fifth of the sorted files is held out. BANDON: the original folders; its
per-date roof and facade masks give the classes.

For class c the state head sees only y_c = [date 1 is c] != [date 2 is c]. Every task uses the
same photos, the same cells, the same initial weights and the same random draws, so the label
is the only thing that differs. Single-date classes are used to build y_c, to score, to fit the
supervised upper bound, and to fix the one free sign of each state (one bit).
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.nn import functional as F

import state_cd as S

Image.MAX_IMAGE_PIXELS = None
# state: y_c only. additive: y_c only, no equality constraint, so it cannot tell "c on both dates" from
# a change; that shows on all cells, not among changed cells, where c occurs at most once per pair.
# shuffled: y_c permuted among changed cells. It still says which cells changed, so its head settles on
# some arbitrary class. For reference only. probe: single-date labels, the upper bound of a linear state.
KINDS = ("state", "additive", "shuffled", "probe")
METRICS = ("change", "all_cells", "state", "direction")
STEPS, HALF = 1200, 256
SECOND = {"water": (0, 0, 255), "ground": (128, 128, 128), "low vegetation": (0, 128, 0), "tree": (0, 255, 0),
          "building": (128, 0, 0), "playground": (255, 0, 0)}  # white: no change, class unknown


# ---------- data: class maps hold 1..K, and 0 where nothing changed and the class is unknown ----------
def read_second(row):
    code = {(r << 16)+(g << 8)+b: k for k, (r, g, b) in enumerate(SECOND.values(), 1)}
    code[0xffffff] = 0
    maps = []
    for p in row["labels"]:
        with Image.open(p) as im:
            if im.mode not in ("RGB", "RGBA", "P"):
                raise SystemExit(f"{p} has mode {im.mode}. The original RGB labels of SECOND are needed, not class indices.")
            rgb = np.array(im.convert("RGB")).astype(np.int64)
        value = (rgb[..., 0] << 16)+(rgb[..., 1] << 8)+rgb[..., 2]
        out = np.full(value.shape, 255, np.uint8)
        for c, k in code.items():
            out[value == c] = k
        if (out == 255).any():
            raise SystemExit(f"{p} contains colours outside the SECOND palette")
        maps.append(out)
    return np.stack(maps)


def read_bandon(row):
    return np.stack([np.array(Image.open(p))+1 for p in row["labels"]])


def list_second(root):
    def rows(folder):
        out = []
        for f in sorted((folder/"im1").glob("*.png")):
            out.append(dict(scene=f.stem, images=(f, folder/"im2"/f.name), labels=(folder/"label1"/f.name, folder/"label2"/f.name)))
        return out
    if (root/"train"/"im1").is_dir():
        train = rows(root/"train")
        if (root/"test"/"label1").is_dir():
            return train, rows(root/"test")
    else:
        train = rows(root)
    cut = len(train)*4//5  # neighbours in file order stay on one side
    return train[:cut], train[cut:]


def list_bandon(root):
    out = []
    for split, folder in (("train", "labels_unch0ch1ig255"), ("val", "labels")):
        rows = []
        for f in sorted((root/split/folder).glob("*/*/*.png")):
            city, dates = f.parts[-3], f.parts[-2].split("VS")
            rows.append(dict(scene=f"{city}/{f.stem}", images=tuple(root/split/"imgs"/city/t/f"{f.stem}.jpg" for t in dates),
                             labels=tuple(root/split/"building_labels"/city/t/f.name for t in dates)))
        out.append(rows)
    return tuple(out)


DATASETS = {"second": (list_second, read_second, list(SECOND), False),
            "bandon": (list_bandon, read_bandon, ["background", "roof", "facade"], True)}  # True: class known everywhere


def load_crops(row, read, count, seed):
    images = np.stack([np.array(Image.open(p).convert("RGB")) for p in row["images"]])
    maps = read(row)
    if images.shape[:3] != maps.shape or images.shape[1] % 256 or images.shape[2] % 256:
        raise SystemExit(f"{row['scene']}: sizes {images.shape} and {maps.shape}. Sides must match and be multiples of 256.")
    spots = [(i, j) for i in range(0, maps.shape[1], 256) for j in range(0, maps.shape[2], 256)]
    keep = sorted(np.random.default_rng(seed).permutation(len(spots))[:count])
    return [(spots[k], images[:, spots[k][0]:spots[k][0]+256, spots[k][1]:spots[k][1]+256],
             maps[:, spots[k][0]:spots[k][0]+256, spots[k][1]:spots[k][1]+256]) for k in keep]


def dino(device):
    """Frozen tokens, prepared as in the notebook's encode(). Input and output are uint8 crops and unit vectors."""
    import timm
    net = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, img_size=448, num_classes=0,
                            pretrained_cfg_overlay={"file": str(Path(os.environ["CD_DINO"]).expanduser())})
    net = net.eval().requires_grad_(False).to(device)
    half = device.type != "cpu"
    net = net.half() if half else net
    mean, std = [torch.tensor(net.pretrained_cfg[k], device=device).view(1, 3, 1, 1) for k in ("mean", "std")]

    @torch.no_grad()
    def embed(rgb):
        big = np.stack([np.array(Image.fromarray(x).resize((448, 448), Image.Resampling.BICUBIC)) for x in rgb.reshape(-1, 256, 256, 3)])
        x = (torch.from_numpy(big).to(device).permute(0, 3, 1, 2).float()/255-mean)/std
        v = net.forward_features(x.half() if half else x)[:, net.num_prefix_tokens:].float()
        return F.normalize(v, dim=-1).half().cpu().numpy().reshape(-1, 2, 32, 32, 768)
    return embed


def choose_cells(v, maps, classes, known, rng, limit=32, calm_limit=16):
    """Pure changed cells (each date at least 75% one class) and unchanged cells. The choice ignores the task."""
    grid = maps.reshape(2, 32, 8, 32, 8)
    frac = np.stack([(grid == k).mean((2, 4)) for k in range(classes+1)], -1)
    top, pure = frac.argmax(-1), (frac.max(-1) >= S.CORE).all(0)
    changed = pure & (top[0] != top[1]) & (top > 0).all(0)
    same = (maps[0] == maps[1]) & (known | (maps[0] == 0))
    busy = 1-torch.from_numpy(same.reshape(32, 8, 32, 8).all((1, 3)).astype(np.float32))
    calm = (F.max_pool2d(busy[None, None], 3, 1, 1)[0, 0] == 0).numpy()
    gap = 1-(v[0].astype(np.float32)*v[1]).sum(-1)
    a, b = rng.permutation(np.flatnonzero(changed))[:limit], np.flatnonzero(calm)
    b = b[np.argsort(-gap.flat[b], kind="stable")]  # half of the unchanged cells look most different
    cut = max(1, len(b)//10)
    b = np.r_[rng.permutation(b[:cut])[:calm_limit//2], rng.permutation(b[cut:])[:calm_limit//2]]
    ids = np.r_[a, b].astype(np.int64)
    kinds = np.where(np.arange(len(ids)) < len(a), True, False)
    cls = top.reshape(2, -1)[:, ids].T.astype(np.uint8)
    if not known:
        cls[~kinds] = 0
    return v.reshape(2, -1, 768)[:, ids].transpose(1, 0, 2), cls, kinds


def build(rows, read, classes, known, embed, crops, batch=8):
    """The cell pool of one split, plus what is needed to pick example crops later."""
    x, cls, changed, scene, spots, share = [], [], [], [], [], []
    count = np.zeros(3, np.int64)  # changed pixels, of which same class on both dates, labelled on one date only
    names = {s: i for i, s in enumerate(dict.fromkeys(r["scene"] for r in rows))}
    held = []

    def flush():
        v = embed(np.stack([h[2] for h in held]))
        for (n, spot, _, maps), z in zip(held, v):
            t, c, k = choose_cells(z, maps, classes, known, np.random.default_rng([n, *spot]))
            x.append(t), cls.append(c), changed.append(k), scene.append(np.full(len(k), names[rows[n]["scene"]]))
            spots.append((n, *spot))
            share.append([((maps[0] == c) != (maps[1] == c)).mean() for c in range(1, classes+1)])
        held.clear()

    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(rows), 32):  # bounded, so decoded images never pile up
            part = rows[start:start+32]
            for n, out in enumerate(pool.map(lambda q: load_crops(q[1], read, crops, q[0]), enumerate(part, start)), start):
                for spot, rgb, maps in out:
                    if not known:
                        a, b = maps
                        count += [((a > 0) | (b > 0)).sum(), ((a == b) & (a > 0)).sum(), ((a > 0) != (b > 0)).sum()]
                    held.append((n, spot, rgb, maps))
                    if len(held) == batch:
                        flush()
            print(f"  {min(start+32, len(rows))}/{len(rows)} pairs", flush=True)
        if held:
            flush()
    return dict(x=np.concatenate(x), cls=np.concatenate(cls), changed=np.concatenate(changed), scene=np.concatenate(scene),
                spots=np.array(spots), share=np.array(share, np.float32), count=count)


# ---------- models ----------
def task_label(cls, c):
    return (cls[:, 0] == c) != (cls[:, 1] == c)


def shuffle_among_changed(y, changed, seed):
    y, ids = y.copy(), np.flatnonzero(changed)
    y[ids] = y[np.random.default_rng(seed).permutation(ids)]
    return y


def evidence(kind, u):
    """Change score from the two single-date scores."""
    return u.sum(1) if kind == "additive" else S.xor_logit(u[:, 0], u[:, 1])


def fit(kind, x, y, seed, device):
    """x: [n, 2, 768] with change labels, or [n, 768] with class labels for the probe."""
    torch.manual_seed(seed)
    head = S.StateHead(x.shape[-1]).to(device)
    draws = torch.rand(STEPS, 2, HALF, generator=torch.Generator().manual_seed(seed))
    groups = [torch.as_tensor(np.flatnonzero(m), device=device) for m in (y, ~y)]
    label = (torch.arange(2*HALF, device=device) < HALF).float()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    picks = [(draws[:, k]*len(g)).long().clamp_max(len(g)-1).to(device) for k, g in enumerate(groups)]
    for t in range(STEPS):
        opt.param_groups[0]["lr"] = 1e-3*(1-t/STEPS)
        u = head(x[torch.cat([g[p[t]] for g, p in zip(groups, picks)])])
        loss = F.binary_cross_entropy_with_logits(u if kind == "probe" else evidence(kind, u), label)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head.eval()


@torch.no_grad()
def score(head, x):
    return torch.cat([head(q).float().cpu() for q in x.split(65536)])


# ---------- scoring ----------
class AUC:
    """AUC under scene weights, so that the bootstrap over scenes needs a single sort."""
    def __init__(self, value, truth, scene):
        order = np.argsort(value, kind="stable")
        self.y, self.g = truth[order], scene[order]

    def __call__(self, weight):
        w = weight[:, self.g]
        pos, neg = w*self.y, w*~self.y
        below = np.cumsum(neg, 1)-neg/2
        return 100*(pos*below).sum(1)/np.maximum(pos.sum(1)*neg.sum(1), 1e-12)


def trainable(cls, scene, c, cells=200, scenes=8):
    """Enough changes of class c, and enough changes that do not involve it."""
    y = task_label(cls, c)
    return min(y.sum(), (~y).sum()) >= cells and min(len(np.unique(scene[y])), len(np.unique(scene[~y]))) >= scenes


def analyse(train, test, names, seeds, device, draws=300):
    ch, te = train["changed"], test["changed"]
    tasks = [c for c in range(1, len(names)+1) if trainable(train["cls"][ch], train["scene"][ch], c) and trainable(test["cls"][te], test["scene"][te], c)]
    print("tasks:", [names[c-1] for c in tasks], " too few cells:", [n for c, n in enumerate(names, 1) if c not in tasks], flush=True)
    if len(tasks) < 2:
        raise SystemExit("Fewer than two tasks have enough cells. Use more pairs or crops.")
    x, z = [torch.from_numpy(d["x"]).to(device) for d in (train, test)]
    # Single-date tokens whose class is known. In SECOND that is every changed cell.
    known, seen = [(d["cls"] > 0) for d in (train, test)]
    one, one_cls = x[torch.as_tensor(known, device=device)], train["cls"][known]
    weight = np.ones((1, test["scene"].max()+1))
    rng = np.random.default_rng(0)
    boot = np.stack([np.bincount(rng.integers(0, weight.shape[1], weight.shape[1]), minlength=weight.shape[1]) for _ in range(draws)]).astype(np.float64)
    weight = np.concatenate([weight, boot])  # row 0 is the point estimate

    rows, saved, table = [], {}, {}
    for kind in KINDS:
        for h in tasks:
            for s in seeds:
                y = task_label(train["cls"], h)
                if kind == "shuffled":
                    y = shuffle_among_changed(y, ch, s)
                head = fit(kind, one, one_cls == h, s, device) if kind == "probe" else fit(kind, x, y, s, device)
                own = score(head, one).numpy()
                sign = 1 if AUC(own, one_cls == h, np.zeros(len(own), int))(np.ones((1, 1)))[0] >= 50 else -1
                saved[f"{kind}/{names[h-1]}/{s}"] = dict(sign=sign, **{k: v.cpu() for k, v in head.state_dict().items()})
                u = score(head, z)
                e, u = evidence(kind, u).numpy(), sign*u.numpy()
                for c in tasks if kind == "state" else [h]:
                    y = task_label(test["cls"], c)
                    turn = y & te
                    parts = dict(change=AUC(e[te], y[te], test["scene"][te]),  # among cells that did change
                                 state=AUC(u[seen], test["cls"][seen] == c, np.repeat(test["scene"][:, None], 2, 1)[seen]),
                                 direction=AUC((u[:, 1]-u[:, 0])[turn], test["cls"][turn, 1] == c, test["scene"][turn]),
                                 all_cells=AUC(e, y, test["scene"]))
                    values = {m: a(weight) for m, a in parts.items()}
                    rows.append(dict(model=kind, seed=s, trained_on=names[h-1], scored_on=names[c-1], sign=sign, **{f"{m}_auc": a[0] for m, a in values.items()}))
                    for m in METRICS:
                        table.setdefault((kind, h, c, m), []).append(values[m])
        print(f"  fitted {kind}", flush=True)
    table = {k: np.mean(v, 0) for k, v in table.items()}  # mean over seeds, one value per bootstrap draw

    alpha = 100*.05/len(tasks)/2  # Bonferroni over the tasks
    out = []
    for c in tasks:
        for m in METRICS:
            own = table["state", c, c, m]
            others = {"label swap": np.max([table["state", h, c, m] for h in tasks if h != c], 0),
                      **{k: table[k, c, c, m] for k in KINDS[1:]}}
            for name, other in others.items():
                if m == "direction" and name == "label swap":
                    continue
                d = own-other
                low, high = np.percentile(d[1:], [alpha, 100-alpha])
                out.append(dict(task=names[c-1], metric=m, against=name, state=own[0], other=other[0], difference=d[0], low=low, high=high))
    return pd.DataFrame(rows), pd.DataFrame(out), saved, [names[c-1] for c in tasks]


def verdict(table):
    """The rule was written before any run on real images.

    The state follows the label if, for every task, the head trained on that label beats the best head
    trained on another label, both at telling which changes matter and at naming the single-date class,
    with an interval above zero for both in at least two thirds of the tasks.
    """
    t = table[(table.against == "label swap") & table.metric.isin(["change", "state"])]
    good = {k: bool((q.low > 0).all()) for k, q in t.groupby("task")}
    add = table[(table.against == "additive") & (table.metric == "all_cells")].set_index("task")
    return dict(state_follows_label=bool((t.difference > 0).all() and np.mean(list(good.values())) >= 2/3), interval_above_zero=good,
                equality_helps=[k for k, q in add.iterrows() if q.low > 0], equality_hurts=[k for k, q in add.iterrows() if q.high < 0])


# ---------- figures ----------
def matrices(args, runs, tasks):
    import viz_state as Z
    plt = Z.plt
    ramp = Z.LinearSegmentedColormap.from_list("auc", [Z.BUILDING, "#f0f0f0", Z.CHANGE])
    fig, ax = plt.subplots(1, 2, figsize=(2.6+1.5*len(tasks), .9+.62*len(tasks)), sharey=True, gridspec_kw=dict(wspace=.08))
    note = {}
    for a, metric, title in zip(ax, ("change_auc", "state_auc"), ("Which changes matter", "Which state was found")):
        m = runs[runs.model == "state"].pivot_table(index="trained_on", columns="scored_on", values=metric).loc[tasks, tasks]
        note[metric] = m.round(1).values.tolist()
        a.imshow(m, cmap=ramp, vmin=0, vmax=100, aspect="auto")
        for r in range(len(tasks)):
            for c in range(len(tasks)):
                a.text(c, r, f"{m.iloc[r, c]:.0f}", ha="center", va="center", fontsize=12, fontweight="bold" if r == c else "normal", color="white" if m.iloc[r, c] > 80 else Z.INK)
        a.set_xticks(range(len(tasks)), [t.replace(" ", "\n") for t in tasks], fontsize=8.5)
        a.set_yticks(range(len(tasks)), tasks, fontsize=8.5)
        a.set_xticks(np.arange(len(tasks))-.5, minor=True), a.set_yticks(np.arange(len(tasks))-.5, minor=True)
        a.grid(which="minor", color="white", lw=2), a.tick_params(which="both", length=0)
        a.spines[:].set_visible(False)
        a.set_title(title, loc="left", fontsize=10), a.set_xlabel("scored on", fontsize=8.5)
    ax[0].set_ylabel("change label used for training", fontsize=8.5)
    Z.save(fig, args, "12_label_swap", dict(tasks=tasks, seeds=int(runs.seed.nunique()), **note), "mean AUC over seeds, chance is 50. Left: changed cells only. Right: single dates of known class")


def photos(args, saved, seed, tasks, test, rows, read, embed, crops):
    """The same crops twice: which changes each task calls relevant, and the state each task sees at date 2."""
    import viz_state as Z
    share, spots = test["share"][:, [args.names.index(t) for t in tasks]], test["spots"]
    third = np.sort(share, 1)[:, -min(3, len(tasks))]  # large when several kinds of change meet in one crop
    pick, used = [], set()
    for i in [*np.argsort(-third, kind="stable"), None]:
        if i is None or len(pick) == 4:
            break
        if rows[spots[i][0]]["scene"] not in used:
            used.add(rows[spots[i][0]]["scene"]), pick.append(int(i))
    rest = [i for i in np.random.default_rng(5).permutation(np.flatnonzero(share.max(1) > .05)) if rows[spots[i][0]]["scene"] not in used]
    pick += [int(i) for i in rest[:1]]
    crop = [[rows[spots[i][0]]["scene"], *spots[i][1:].tolist()] for i in pick]
    rule = "4 test crops where the third most affected class covers the largest area, then 1 random crop with more than 5% change"
    grids = [Z.grid(len(pick), 3+len(tasks)), Z.grid(len(pick), 1+len(tasks))]
    for r, i in enumerate(pick):
        n, *spot = spots[i].tolist()
        rgb, maps = next((a, b) for s, a, b in load_crops(rows[n], read, crops, n) if list(s) == spot)
        v = embed(rgb[None])
        a, b = grids[0][1][r], grids[1][1][r]
        a[0].imshow(rgb[0]), a[1].imshow(rgb[1]), a[2].imshow(Z.up(Z.gap(dict(v=v))[0]), cmap=Z.LOOK, vmin=0, vmax=.9), b[0].imshow(rgb[1])
        for k, t in enumerate(tasks):
            head = S.StateHead()
            head.load_state_dict({q: w for q, w in saved[f"state/{t}/{seed}"].items() if q != "sign"})
            u, c = head(torch.from_numpy(v).float()).detach(), args.names.index(t)+1
            for ax, p, y, color in ((a[3+k], evidence("state", u)[0], (maps[0] == c) != (maps[1] == c), Z.CHANGE),
                                    (b[1+k], saved[f"state/{t}/{seed}"]["sign"]*u[0, 1], maps[1] == c, Z.CROPLAND)):
                ax.imshow(Z.tint(rgb[1], (torch.sigmoid(p).numpy(), color)))
                if y.any() and not y.all():
                    ax.contour(np.arange(256)+.5, np.arange(256)+.5, y, [.5], colors=Z.INK, linewidths=.8)
    names = [t.replace(" ", "\n") for t in tasks]
    lift = 1.36 if any("\n" in t for t in names) else 1.19
    for (fig, ax), first, title, color, top in zip(grids, (("Date 1", "Date 2", "Appearance gap\n(dark = large)"), ("Photo",)),
                                                   ("Relevant to the task (outline: change label)", "State learned from each change label (outline: true class)"), (Z.CHANGE, Z.CROPLAND), (1.36, lift)):
        Z.heads_row(ax[0], (*first, *names))
        a = ax[0, len(first)]
        a.plot([.02, len(tasks)+.04*(len(tasks)-1)-.02], [top, top], color=color, lw=2.5, transform=a.transAxes, clip_on=False)
        a.text(.02, top+.04, title, transform=a.transAxes, fontsize=9, va="bottom")
    Z.save(grids[0][0], args, "13_one_change_many_tasks", dict(tasks=tasks, crops=crop), rule)
    Z.save(grids[1][0], args, "14_one_photo_many_states", dict(tasks=tasks, crops=crop), rule+". In SECOND the true class is known only where something changed")


# ---------- run ----------
def run(args, embed, device):
    lister, read, names, known = DATASETS[args.data]
    splits = list(lister(args.root))
    for k, limit in enumerate((args.pairs, args.test_pairs)):
        if not splits[k]:
            raise SystemExit(f"No {'train' if k == 0 else 'test'} pairs under {args.root}")
        if limit:
            splits[k] = [splits[k][i] for i in sorted(np.random.default_rng(0).permutation(len(splits[k]))[:limit])]
    both = {r["scene"] for r in splits[0]} & {r["scene"] for r in splits[1]} if args.data == "bandon" else ()
    if both:
        raise SystemExit(f"{len(both)} places are in both splits")
    args.out.mkdir(parents=True, exist_ok=True)
    args.log, args.names = {}, names
    pools = []
    for split, rows in zip(("train", "test"), splits):
        file, mark = args.out/f"cells_{split}.npz", json.dumps([args.data, args.crops, [[r["scene"], str(r["images"][0].parent.name), str(r["images"][1].parent.name)] for r in rows]])
        if file.is_file() and str(np.load(file)["mark"]) == mark:
            pools.append(dict(np.load(file)))
        else:
            print(f"{split}: {len(rows)} pairs", flush=True)
            pools.append(build(rows, read, len(names), known, embed(), args.crops))
            np.savez(file, mark=mark, **pools[-1])
    train, test = pools
    runs, table, saved, tasks = analyse(train, test, names, args.seeds, device)
    runs.to_csv(args.out/"runs.csv", index=False), table.to_csv(args.out/"contrasts.csv", index=False)
    torch.save(saved, args.out/"heads.pt")
    note = dict(data=args.data, pairs=[len(s) for s in splits], scenes=[len(set(r["scene"] for r in s)) for s in splits], crops=args.crops,
                changed_cells=[int(p["changed"].sum()) for p in pools], seeds=args.seeds, **verdict(table))
    if not known:  # changes the state model cannot represent, e.g. an old building replaced by a new one
        n = train["count"]+test["count"]
        note |= dict(changed_pixels_with_same_class_percent=round(100*float(n[1]/max(1, n[0])), 3), changed_pixels_labelled_on_one_date_percent=round(100*float(n[2]/max(1, n[0])), 3))
    (args.out/"summary.json").write_text(json.dumps(note, indent=2)+"\n", encoding="utf-8")
    print(table.round(1).to_string(index=False)), print(json.dumps(note, indent=2), flush=True)
    matrices(args, runs, tasks)
    photos(args, saved, args.seeds[0], tasks, test, splits[1], read, embed(), args.crops)
    return runs, table, note


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--second", type=Path), g.add_argument("--bandon", type=Path)
    p.add_argument("--pairs", type=int, default=0, help="training pairs, 0 for all"), p.add_argument("--test-pairs", type=int, default=0)
    p.add_argument("--crops", type=int, default=4, help="256 x 256 crops per pair"), p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--out", type=Path)
    q = p.parse_args()
    data = "second" if q.second else "bandon"
    args = SimpleNamespace(data=data, root=(q.second or q.bandon).expanduser(), pairs=q.pairs, test_pairs=q.test_pairs, crops=q.crops,
                           seeds=[int(s) for s in q.seeds.split(",")], out=q.out or Path("ch_state/label_swap")/(data+(f"_{q.pairs}" if q.pairs else "")))
    pick = os.getenv("CD_DEVICE", "auto")
    device = torch.device(pick if pick != "auto" else "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    made = []
    run(args, lambda: made[0] if made else made.append(dino(device)) or made[0], device)


if __name__ == "__main__":
    main()
