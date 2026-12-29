"""Train the latent-state branches next to L0 and L2. The notebook is read, never edited.

    CD_DEVICE=cpu  CD_SMOKE=1 python run_state.py              # wiring only
    CD_DEVICE=cuda CD_SMOKE=0 python run_state.py              # all source tiles
    CD_DEVICE=cuda CD_SMOKE=0 CD_TILES=16 python run_state.py  # few labelled tiles

Extra options: CD_SEEDS=0,1,2,3,4   CD_BRANCHES=L0,L2,M2   CD_MIN_STEPS=200
CD_EXTRA=gz=/data/CD_GZ,egy=/data/EGY   more targets, each {train,val,test}/{A,B,label}
CD_BACKBONE=dinov2|dinov3|clip|mae|sup   another frozen ViT-B, everything else unchanged
"""
import copy
import gc
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CD_L_OUT", "./ch_state")

import numpy as np
import pandas as pd
import torch

import backbones as B
import state_cd as S
from run import NOTEBOOK

# L0, L2: unchanged baselines. M*: + recombination. M2_rand: same rate, shuffled labels.
# M2_all: every recombined pair is called a change, no state head involved in the label.
# F2: M2 whose prediction also adds the state evidence (+769 parameters at inference).
PARENT = {"L0": "L0", "L2": "L1", "M0": "L0", "M2": "L1", "M2_rand": "L1", "M2_all": "L1", "F2": "L1"}
MIX = ("M0", "M2", "M2_rand", "M2_all", "F2")
CONTRASTS = [("L2", "L0"), ("M0", "L0"), ("M2", "L2"), ("M2", "M2_rand"), ("M2", "M2_all"), ("F2", "M2"), ("F2", "L2")]
W_MIX, STATE_LR, STATE_WD = .5, 1e-3, 1e-2
BACKBONE = os.getenv("CD_BACKBONE", "dinov2")
TILES = int(os.getenv("CD_TILES", "0"))
MIN_STEPS = int(os.getenv("CD_MIN_STEPS", "200"))
NAMES = [k for k in os.getenv("CD_BRANCHES", ",".join(PARENT)).split(",") if k]
EXTRA = dict(x.split("=", 1) for x in os.getenv("CD_EXTRA", "").split(",") if x)
LAST_CELL = "local-29"  # definitions, self-checks and features. Nothing is trained up to here.


def load_notebook(kind="state", files=("state_cd.py", "backbones.py", "run_state.py"), **options):
    if BACKBONE not in B.ZOO:
        raise SystemExit(f"CD_BACKBONE must be one of {sorted(B.ZOO)}")
    n = {"__name__": "v2dg"}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] != "code":
            continue
        exec(compile("".join(cell["source"]), f"{NOTEBOOK.name}#{cell['id']}", "exec"), n)
        if cell["id"] == "local-01" and os.getenv("CD_SEEDS"):
            n["SEEDS"] = [int(s) for s in os.environ["CD_SEEDS"].split(",")]
        if cell["id"] == "local-03":
            B.set_model(n, BACKBONE)
        if cell["id"] == "local-05" and TILES and BACKBONE != "dinov2":
            # No old cache exists for these encoders: extract only the tiles that will be used.
            used = set().union(*(chosen_tiles(n, s) for s in n["SEEDS"]))
            n["ROWS"]["train"] = [r for r in n["ROWS"]["train"] if n["tile_name"](r[0]) in used]
        if cell["id"] == "local-09":
            B.install(n, BACKBONE)
        if cell["id"] == "local-10":
            here = Path(__file__).parent
            config = dict(base=n["digest"](n["CONFIG"]), tiles=TILES, min_steps=MIN_STEPS if TILES else None,
                          w_mix=W_MIX, lr=STATE_LR, wd=STATE_WD, backbone=BACKBONE, **options,
                          code=[n["file_sha"](here/f) for f in files])
            n["TOKEN"] = n["digest"](config)
            parts = [kind, BACKBONE if BACKBONE != "dinov2" else "", f"t{TILES}" if TILES else "", n["TOKEN"]]
            n["RUN"] = n["OUT_ROOT"]/n["MODE"]/"_".join(p for p in parts if p)
            n["RUN"].mkdir(parents=True, exist_ok=True)
            n["save_json"](n["RUN"]/"config.json", dict(config, notebook=n["CONFIG"]))
            print("Run", n["RUN"], flush=True)
        if cell["id"] == LAST_CELL:
            break
    n["POLICY"].update(M0=("none", False, False),
                       **{k: ("euclid", True, False) for k in ("M2", "M2_rand", "M2_all", "F2")})
    if TILES > len(n["TRAIN_TILES"]):
        raise SystemExit(f"CD_TILES={TILES}, only {len(n['TRAIN_TILES'])} source tiles")
    return n


def route(n, k, ep):
    if ep <= n["WARM"]:
        return "L0"
    return PARENT[k] if ep <= n["METRIC_END"] else k


def chosen_tiles(n, seed):
    """Nested subsets: the first 4 tiles of a seed are also in its first 16."""
    names = np.random.default_rng(91+seed).permutation(sorted(n["TRAIN_TILES"]))
    return set(names[:TILES].tolist())


def load_subset(n, tiles):
    out = dict(v=[], rgb=[], y=[], keys=[])
    for p in n["PARTS"]["train"]:
        ids = [i for i, r in enumerate(p["rows"]) if n["tile_name"](r[0]) in tiles]
        if ids:
            b = n["base"](p)
            for k in ("v", "rgb", "y"):
                out[k].append(b[k][ids].clone())
            out["keys"] += [b["keys"][i] for i in ids]
    data = {k: torch.cat(out[k]) for k in ("v", "rgb", "y")}
    size = sum(x.numel()*x.element_size() for x in data.values())/2**30
    print(f"{len(tiles)} tiles, {len(out['keys'])} crops, {size:.1f} GiB held in memory", flush=True)
    return dict(data, keys=out["keys"])


def subset_batches(n, data, epoch_seed):
    """Repeat a small subset until MIN_STEPS updates, with a fresh order and D4 draw each time."""
    rng, size, total, step = np.random.default_rng(epoch_seed), n["BATCH"], len(data["keys"]), 0
    while step < MIN_STEPS:
        order = rng.permutation(total)
        for i in range(0, total, size):
            ids = torch.as_tensor(order[i:i+size])
            geom = (int(rng.integers(4)), rng.random() < .5)
            yield (n["transform"](n["dev"](data["v"][ids]), (2, 3), geom),
                   n["transform"](n["image_tensor"](data["rgb"][ids]), (-2, -1), geom),
                   n["transform"](n["dev"](data["y"][ids]), (-2, -1), geom), [data["keys"][j] for j in ids])
            step += 1
            if step == MIN_STEPS:
                return


def new_head(n, seed, saved=None):
    torch.manual_seed(910000+seed)
    head = S.StateHead(n["DIM"]).to(n["DEVICE"])
    opt = torch.optim.AdamW(head.parameters(), lr=STATE_LR, weight_decay=STATE_WD)
    if saved:
        head.load_state_dict(saved["model"])
        opt.load_state_dict(copy.deepcopy(saved["opt"]))
    return head, opt


def train_seed(n, seed):
    folder, dev, eps = n["seed_dir"](seed), n["DEVICE"], n["EPOCHS"]
    path = folder/"state_last.pt"
    st = n["load_pt"](path) if path.is_file() else dict(epoch=0, current={}, head=None, best={}, history=[], prior=[0., 0.])
    if st["epoch"] == eps:
        return
    subset = load_subset(n, chosen_tiles(n, seed)) if TILES else None
    if subset is not None and not subset["y"].any():
        raise ValueError(f"Seed {seed}: the {TILES} chosen tiles contain no change")
    conf = .01 if n["SMOKE"] else S.CONF  # a few smoke steps never reach a confident state
    for ep in range(st["epoch"]+1, eps+1):
        begin = time.perf_counter()
        mapping = {k: route(n, k, ep) for k in NAMES}
        prev = st["current"]
        nets = {k: n["branch_init"](k, seed, prev.get(route(n, k, ep-1) if k in PARENT else ("L0" if ep-1 <= n["WARM"] else k)))
                for k in dict.fromkeys(mapping.values())}
        head, head_opt = new_head(n, seed, st["head"])
        for g in head_opt.param_groups:
            g["lr"] = STATE_LR*(1-(ep-1)/eps)
        # Streams of the notebook's train_seed, so that L0 and L2 follow the same trajectory.
        es = seed*100000+ep
        torch.manual_seed(es)
        rng, graph_rng = np.random.default_rng(es+234561), np.random.default_rng(es+456781)
        gens = {k: n["generator"](es+778031) for k in nets}
        cell_rng, mix_rng, null_rng = [np.random.default_rng(es+x) for x in (611953, 822161, 933199)]
        memory, teacher = {k: None for k in nets}, {}
        log = {k: np.zeros(2) for k in nets}
        slog, steps, triples = np.zeros(4), 0, 0
        stream = n["batches"]("train", es) if subset is None else subset_batches(n, subset, es)
        for step, (v, rgb, y, keys) in enumerate(stream, 1):
            steps = step
            st["prior"] = [st["prior"][0]+float(y.mean())*len(keys), st["prior"][1]+len(keys)]
            prior = st["prior"][0]/st["prior"][1]
            cells = S.pure_cells(v, y, cell_rng)
            if cells is not None:
                loss = S.state_loss(head, *cells)
                head_opt.zero_grad(set_to_none=True)
                loss.backward()
                head_opt.step()
                slog[:2] += [float(loss.detach()), 1]
            pack = graph = None
            if ep > n["WARM"]:
                pack = n["local_pack"](v, y, keys, rng)
                if pack["n"]:
                    graph = n["make_graph"](pack, teacher, graph_rng, ep > n["METRIC_END"])
                    triples += int(graph["counts"][0])
            if ep > n["METRIC_END"]:
                tile = torch.as_tensor([n["TRAIN_TILES"][n["tile_name"](k)] for k in keys], device=dev)
                perm = torch.as_tensor(mix_rng.permutation(len(keys)), device=dev)
            for k, b in nets.items():
                for opt in b.opts.values():
                    opt.zero_grad(set_to_none=True)
                active = b.proj is not None and graph is not None
                fused = S.Fused(b.net, head) if k == "F2" else None
                out, h = (fused or b.net)(v, rgb, True)
                bce, dice = n["seg"](out, y)
                loss = bce+dice
                if active:
                    rank, hl, pl, memory[k], *_ = n["auxiliary"](b, h, pack, graph, memory[k], gens[k], 1.)
                    loss = loss+n["W_RANK"]*rank+n["W_HIER"]*(hl+n["W_NODE"]*pl)
                if k in MIX:
                    mix, info = S.mix_loss(b.net, v, head, tile, perm, prior, fused, null_rng if k == "M2_rand" else None, conf, k == "M2_all")
                    loss = loss+W_MIX*mix
                    log[k][1] += float(mix.detach())
                    if k == next(x for x in nets if x in MIX):
                        slog[2:] += [info["cells"], info["rate"]*info["cells"]]
                loss.backward()
                for name, mod in b.mods.items():
                    if name != "net" and (not active or (not graph["rank"].shape[1] and b.nodes is None)):
                        continue
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 5.)
                    b.opts[name].step()
                log[k][0] += float((bce+dice).detach())
            if step % n["LOG_EVERY"] == 0:
                print(f"seed {seed} ep {ep} step {step}  state loss {slog[0]/max(1, slog[1]):.3f}  {time.perf_counter()-begin:.0f}s", flush=True)
        if ep > n["METRIC_END"] and any(k in MIX for k in nets) and not slog[2]:
            print("No confident recombined cell in this epoch. M* and F2 received no extra supervision.")
        if ep > n["WARM"] and not triples:
            print("No local ranking triple in this epoch. Expected only with very few tiles.")
        frozen = copy.deepcopy(head).eval()
        val = n["evaluate"]({k: S.Fused(b.net, frozen) if k == "F2" else b.net for k, b in nets.items()}, "val")
        st["current"] = {k: n["freeze_branch"](b) for k, b in nets.items()}
        st["head"] = n["on_cpu"](dict(model=head.state_dict(), opt=head_opt.state_dict()))
        for k, lead in mapping.items():
            f1 = val[lead]["F1"]
            if not np.isfinite(log[lead]).all():
                raise FloatingPointError((seed, ep, lead))
            # Plain floats: numpy scalars cannot be read back with weights_only=True.
            stats = dict(seg_loss=log[lead][0]/steps, mix_loss=log[lead][1]/steps, state_loss=slog[0]/max(1, slog[1]),
                         mix_cells=slog[2]/steps, mix_change_rate=slog[3]/max(1, slog[2]), source_change_rate=prior, val_F1=f1)
            st["history"].append(dict(model=k, leader=lead, seed=seed, epoch=ep, steps=steps,
                                      **{name: float(x) for name, x in stats.items()}))
            if k not in st["best"] or f1 > st["best"][k]["F1"]:
                st["best"][k] = dict(epoch=ep, F1=f1, leader=lead, state=st["current"][lead]["models"]["net"],
                                     head=st["head"]["model"], fused=lead == "F2")
        st["epoch"] = ep
        n["save_pt"](path, st)
        n["save_csv"](folder/"history.csv", pd.DataFrame(st["history"]))
        print(f"seed {seed} ep {ep:02d}/{eps} {time.perf_counter()-begin:.0f}s  LEVIR val F1",
              "  ".join(f"{k} {val[lead]['F1']:.2f}" for k, lead in mapping.items()), flush=True)
    for k, best in st["best"].items():
        n["save_pt"](folder/f"{k}_best.pt", dict(best, name=k, seed=seed, run=n["TOKEN"]))


def add_target(n, name, root):
    if not re.fullmatch(r"[a-z0-9]+", name) or name in n["ROWS"]:
        raise ValueError(f"Target name {name!r} must be new, lower case letters and digits")
    rows = []
    for phase in ("train", "val", "test"):
        folder = Path(root).expanduser()/phase
        if folder.is_dir():
            a, b, y = [n["file_map"](folder/s) for s in ("A", "B", "label")]
            if not a.keys() == b.keys() == y.keys():
                raise ValueError(f"A, B and label differ in {folder}")
            rows += [(k, a[k], b[k], y[k]) for k in a]
    if not rows or len({r[0] for r in rows}) != len(rows) or not all(re.fullmatch(r".+_\d+_\d+", r[0]) for r in rows):
        raise ValueError(f"{root}: need unique names that end in two crop coordinates")
    rows.sort()
    np.random.default_rng(42).shuffle(rows)
    n["ROWS"][name] = rows[:16] if n["SMOKE"] else rows
    n["LEGACY"][name] = n["LEGACY_MANIFEST"][name] = None


@torch.no_grad()
def state_ap(n, head, split):
    """Average precision of the state alone on pure cells, at their natural frequency."""
    s, t = [], []
    for v, _, y, _ in n["batches"](split):
        frac = torch.nn.functional.avg_pool2d(y[:, None].float(), 8, 8)[:, 0]
        near = torch.nn.functional.max_pool2d(frac[:, None], 3, 1, 1)[:, 0]
        keep = (frac >= S.CORE) | (near == 0)
        s.append(S.xor_logit(*head(v).unbind(1))[keep].cpu().numpy())
        t.append((frac >= S.CORE)[keep].cpu().numpy())
    t = np.concatenate(t)[np.argsort(-np.concatenate(s), kind="stable")]
    return float(100*((np.cumsum(t)/np.arange(1, len(t)+1))[t]).mean()) if t.any() else None


def add_thresholds(folder, rows, source="val"):
    """Threshold picked on the source validation split, plus the best possible one.

    A gain that only shows at 0.5 and vanishes here is a shift of the operating point.
    """
    cut = {}
    for r in sorted(rows, key=lambda r: r["split"] != source):
        pr = pd.read_csv(folder/f"{r['model']}_{r['split']}_pr.csv")
        f1 = (2*pr.precision*pr.recall/(pr.precision+pr.recall).clip(lower=1e-9)).to_numpy()
        if r["split"] == source:
            cut[r["model"]] = int(f1.argmax())
        r["F1_source_threshold"], r["F1_oracle"] = float(f1[cut[r["model"]]]), float(f1.max())
    return rows


def evaluate_seed(n, seed, splits):
    folder, nets, meta = n["seed_dir"](seed), {}, {}
    for k in NAMES:
        ck = n["load_pt"](folder/f"{k}_best.pt")
        assert ck["run"] == n["TOKEN"]
        net = n["create_model"](n["SPEC"], seed)
        net.load_state_dict(ck["state"])
        head = S.StateHead(n["DIM"]).to(n["DEVICE"])
        head.load_state_dict(ck["head"])
        nets[k] = (S.Fused(net, head) if ck["fused"] else net).eval()
        meta[k] = dict(epoch=ck["epoch"], leader=ck["leader"], trainable=sum(p.numel() for p in nets[k].parameters()))
    head = S.StateHead(n["DIM"]).to(n["DEVICE"])
    head.load_state_dict(n["load_pt"](folder/"state_last.pt")["head"]["model"])
    rows = []
    for split in splits:
        cached = folder/f"metrics_{split}.json"
        if cached.is_file():
            rows += json.loads(cached.read_text())
        else:
            ap = state_ap(n, head, split)
            scores = n["evaluate"](nets, split, detail=True, save_dir=folder)
            new = [dict(model=k, seed=seed, split=split, tiles=TILES or 445, state_cell_AP=ap, **meta[k], **s) for k, s in scores.items()]
            n["save_json"](cached, new)
            rows += new
    return add_thresholds(folder, rows)


def compare(n, table, splits, draws=2000):
    keys = ["F1", "F1_source_threshold", "F1_oracle", "AP", "precision", "recall", "small_recall", "empty_fp_per_M"]
    out = []
    for split in splits:
        parts = []
        for s in n["SEEDS"]:
            c = pd.read_csv(n["seed_dir"](s)/f"crops_{split}.csv.gz")
            parts.append(c.groupby(["model", "block"])[["TP", "FP", "FN"]].sum())
        blocks = sorted(parts[0].index.get_level_values(1).unique())
        rng = np.random.default_rng(20261229)
        w = rng.multinomial(len(blocks), [1/len(blocks)]*len(blocks), size=draws)
        sw = rng.multinomial(len(parts), [1/len(parts)]*len(parts), size=draws)/len(parts)
        boot = {}
        for k in NAMES:
            f = []
            for p in parts:
                tp, fp, fn = (w@p.loc[k].loc[blocks].to_numpy(float)).T
                f.append(200*tp/np.maximum(1, 2*tp+fp+fn))
            boot[k] = (sw*np.array(f).T).sum(1)
        by = table[table.split == split].set_index(["model", "seed"])
        for a, b in CONTRASTS:
            if a in NAMES and b in NAMES:
                d = by.loc[a, keys].astype(float)-by.loc[b, keys].astype(float)
                lo, hi = np.quantile(boot[a]-boot[b], [.025, .975])
                out.append(dict(split=split, contrast=f"{a}-{b}", seeds=len(d), wins=int((d.F1 > 0).sum()),
                                F1_lo=lo, F1_hi=hi, **{"d_"+k: d[k].mean() for k in keys}))
    return pd.DataFrame(out)


def open_targets(n):
    n["ROWS"].update(n["scan"](n["WHU_ROOT"], whu=True))
    for name, root in EXTRA.items():
        add_target(n, name, root)
    splits = ["val", "test", "whu", *EXTRA]
    for s in splits[1:]:
        n["prepare"](s)
    return splits


def main():
    if set(NAMES)-set(PARENT):
        raise SystemExit(f"Unknown branches {sorted(set(NAMES)-set(PARENT))}")
    n = load_notebook(branches=NAMES)
    for seed in n["SEEDS"]:
        train_seed(n, seed)
        gc.collect()
    # Targets are opened only after every seed has finished training.
    splits = open_targets(n)
    table = pd.DataFrame([r for s in n["SEEDS"] for r in evaluate_seed(n, s, splits)])
    pairs = compare(n, table, splits, 200 if n["SMOKE"] else 2000)
    n["save_csv"](n["RUN"]/"metrics_by_seed.csv", table)
    n["save_csv"](n["RUN"]/"paired_deltas.csv", pairs)
    show = ["F1", "F1_source_threshold", "F1_oracle", "AP", "precision", "recall", "state_cell_AP"]
    print(table.groupby(["split", "model"], sort=False)[show].mean().round(2).to_string())
    print(pairs.round(2).to_string(index=False))
    print("Smoke run finished. The numbers mean nothing." if n["SMOKE"] else "Finished", n["RUN"])


if __name__ == "__main__":
    main()
