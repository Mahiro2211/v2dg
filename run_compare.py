"""Train competing detectors on exactly the batches that run_state.py uses.

    CD_DEVICE=cpu  CD_SMOKE=1 python run_compare.py                              # wiring only
    CD_DEVICE=cuda CD_TILES=16 python run_compare.py                             # frozen features
    CD_DEVICE=cuda CD_TILES=16 CD_METHODS=lora,lora_mix python run_compare.py    # trained encoder
    CD_DEVICE=cuda CD_METHODS=upper python run_compare.py                        # needs WHU labels

Methods: cos probe bswap xattn lora cvit_s cvit_b upper. Add _mix to any trained one except
upper for cross-scene recombination. Each method keeps its own files, so runs can be split
over GPUs, stopped and resumed. python summarize.py puts everything next to run_state.py.

Shared with run_state.py: CD_TILES CD_SEEDS CD_EXTRA CD_BACKBONE CD_MIN_STEPS
CD_LR=lora=1e-4,cvit_b=5e-5   other base rates. summarize.py keeps the best on source val
CD_CKPT=1                     gradient checkpointing, less memory and slower
"""
import gc
import json
import math
import os
import time
import zlib

import numpy as np
import pandas as pd
import torch

import baselines as M
import run_state as R
import state_cd as S

METHODS = [k for k in os.getenv("CD_METHODS", "cos,probe,bswap,xattn").split(",") if k]
RATES = {k: float(x) for k, x in (p.split("=") for p in os.getenv("CD_LR", "").split(",") if p)}
FILES = ("state_cd.py", "backbones.py", "baselines.py", "run_state.py", "run_compare.py")


def rate(plan, step, total):
    """Factor on the base rate at update `step` of `total`, counted from 0."""
    if plan == "const":
        return 1.
    t = step/total
    if plan == "poly":  # ChangeViT: 200 updates of warm-up, then power .9
        warm = min(200, total//10)
        return .1+.9*(step+1)/warm if step < warm else (1-t)**.9
    share, low = dict(cosine=(.1, 0.), floor=(.2, .1))[plan]
    if t < share:
        return max(.01, t/share)
    return low+(1-low)*.5*(1+math.cos(math.pi*(t-share)/(1-share)))


def open_upper(n):
    """WHU `train_*` crops: the official training area, disjoint from the `test_*` area.
    The last fifth of its rows is kept apart to choose the epoch and the threshold."""
    if "upval" in n["ROWS"]:
        return
    rows = []
    for phase in ("train", "val", "test"):
        a, b, y = [n["file_map"](n["WHU_ROOT"]/phase/s) for s in ("A", "B", "label")]
        rows += [(k, a[k], b[k], y[k]) for k in sorted(a) if k.startswith("train_")]
    assert rows and len({r[0] for r in rows}) == len(rows)
    line = {r[0]: int(r[0].split("_")[-2]) for r in rows}
    edge = sorted(set(line.values()))[-max(1, len(set(line.values()))//5)]
    np.random.default_rng(42).shuffle(rows)
    for split, part in (("uptrain", [r for r in rows if line[r[0]] < edge]), ("upval", [r for r in rows if line[r[0]] >= edge])):
        n["ROWS"][split] = part[:24] if n["SMOKE"] else part
        n["LEGACY"][split] = n["LEGACY_MANIFEST"][split] = None
        n["prepare"](split)


def train(n, seed, name, data):
    folder, eps, dev = n["seed_dir"](seed)/name, n["EPOCHS"], n["DEVICE"]
    path = folder/"last.pt"
    st = n["load_pt"](path) if path.is_file() else dict(epoch=0, prior=[0., 0.], history=[], best_F1=-1.)
    if st["epoch"] == eps or name == "cos":
        return
    base, mix = name.removesuffix("_mix"), name.endswith("_mix")
    source, held = ("uptrain", "upval") if base == "upper" else ("train", "val")
    kind, lr, wd, plan = M.RECIPES[base]
    net = M.build(n, name, seed)
    parts = M.groups(net, RATES.get(name, lr), n["LR"])
    opt = torch.optim.AdamW(parts, weight_decay=wd) if kind == "adamw" else \
        torch.optim.Adam(parts, weight_decay=wd, betas=(.9, .99) if base.startswith("cvit") else (.9, .999))
    if st["epoch"]:
        M.load_own(net, st["net"])
        opt.load_state_dict(st["opt"])
    top = [g["lr"] for g in parts]
    free = [p for g in parts for p in g["params"]]
    size = R.MIN_STEPS if data else sum(-(-len(p["rows"])//n["BATCH"]) for p in n["PARTS"][source])
    conf = .01 if n["SMOKE"] else S.CONF
    for ep in range(st["epoch"]+1, eps+1):
        begin, es, log = time.perf_counter(), seed*100000+ep, np.zeros(4)
        # Same generators as run_state.train_seed: identical batches, state head and scene pairs.
        cell_rng, mix_rng = np.random.default_rng(es+611953), np.random.default_rng(es+822161)
        if mix:
            head, head_opt = R.new_head(n, seed, st.get("head"))
            for g in head_opt.param_groups:
                g["lr"] = R.STATE_LR*(1-(ep-1)/eps)
        net.train()
        stream = R.subset_batches(n, data, es) if data else n["batches"](source, es)
        for step, (v, rgb, y, keys) in enumerate(stream):
            done = (ep-1)*size+step
            for g, x in zip(opt.param_groups, top):
                g["lr"] = x*rate(plan, done, eps*size)
            if mix:
                st["prior"] = [st["prior"][0]+float(y.mean())*len(keys), st["prior"][1]+len(keys)]
                cells = S.pure_cells(v, y, cell_rng)
                if cells is not None:
                    loss = S.state_loss(head, *cells)
                    head_opt.zero_grad(set_to_none=True)
                    loss.backward()
                    head_opt.step()
            # Dropout and date order depend on the method and the step only, not on what ran before.
            torch.manual_seed(zlib.crc32(f"{base}/{seed}/{done}".encode()))
            if getattr(net, "exchange", False):
                swap = (torch.rand(len(keys)) < .5).to(dev)
                v = torch.where(swap[:, None, None, None, None], v.flip(1), v)
                rgb = torch.where(swap[:, None, None, None, None], rgb.flip(1), rgb)
            opt.zero_grad(set_to_none=True)
            if mix and ep > n["METRIC_END"]:
                a, b = net.encode(v, rgb)
                loss = sum(n["seg"](net.pixels(a, b, rgb), y))
                log[0] += float(loss.detach())
                tile = torch.as_tensor([n["TRAIN_TILES"][n["tile_name"](k)] for k in keys], device=dev)
                perm = torch.as_tensor(mix_rng.permutation(len(keys)), device=dev)
                _, label, valid = S.recombine(v, head, tile, perm, conf)
                if valid.any():
                    with M.keep_statistics(net):
                        z = net.cells(a, tuple(t[perm] for t in b))
                    extra, share = S.cell_loss(z, label, valid, st["prior"][0]/st["prior"][1])
                    loss = loss+R.W_MIX*extra
                    log[1:] += [float(extra.detach()), int(valid.sum()), share*int(valid.sum())]
            else:
                loss = sum(n["seg"](net(v, rgb), y))
                log[0] += float(loss.detach())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(free, 5.)
            opt.step()
            if (step+1) % n["LOG_EVERY"] == 0:
                print(f"{name} seed {seed} ep {ep} step {step+1}/{size}  {time.perf_counter()-begin:.0f}s", flush=True)
        if not np.isfinite(log).all():
            raise FloatingPointError((name, seed, ep))
        if mix and ep > n["METRIC_END"] and not log[2]:
            print("No confident recombined cell in this epoch. The detector got no extra supervision.")
        f1 = n["evaluate"]({name: net}, held)[name]["F1"]
        own = n["on_cpu"](M.own_state(net))
        st["history"].append(dict(model=name, seed=seed, epoch=ep, steps=step+1, val_F1=float(f1), lr=float(opt.param_groups[0]["lr"]),
                                  **{k: float(x) for k, x in dict(seg_loss=log[0]/(step+1), mix_loss=log[1]/(step+1),
                                     mix_cells=log[2]/(step+1), mix_change_rate=log[3]/max(1, log[2])).items()}))
        if f1 > st["best_F1"]:
            st["best_F1"] = float(f1)
            n["save_pt"](folder/"best.pt", dict(name=name, run=n["TOKEN"], epoch=ep, F1=float(f1), state=own))
        st.update(epoch=ep, net=own, opt=n["on_cpu"](opt.state_dict()))
        if mix:
            st["head"] = n["on_cpu"](dict(model=head.state_dict(), opt=head_opt.state_dict()))
        n["save_pt"](path, st)
        n["save_csv"](folder/"history.csv", pd.DataFrame(st["history"]))
        print(f"{name} seed {seed} ep {ep:02d}/{eps} {time.perf_counter()-begin:.0f}s  val F1 {f1:.2f}", flush=True)


def evaluate(n, seed, name, splits):
    folder = n["seed_dir"](seed)/name
    held = "upval" if name == "upper" else "val"
    splits = ["upval", "whu"] if name == "upper" else splits
    net, meta = None, None
    for split in splits:
        if (folder/f"metrics_{split}.json").is_file():
            continue
        if net is None:
            net, ck = M.build(n, name, seed), dict(epoch=0)
            if name != "cos":
                ck = n["load_pt"](folder/"best.pt")
                assert ck["run"] == n["TOKEN"] and ck["name"] == name
                M.load_own(net, ck["state"])
            meta = dict(model=name, seed=seed, tiles=R.TILES or 445, epoch=ck["epoch"],
                        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad))
        scores = n["evaluate"]({name: net}, split, detail=True, save_dir=folder)[name]
        n["save_json"](folder/f"metrics_{split}.json", dict(meta, split=split, **scores))
    rows = [json.loads((folder/f"metrics_{s}.json").read_text()) for s in splits]
    n["save_json"](folder/"metrics.json", R.add_thresholds(folder, rows, held))
    return rows


def main():
    unknown = (set(METHODS)-set(M.NAMES)) | (set(RATES)-set(M.NAMES))
    if unknown:
        raise SystemExit(f"Unknown methods {sorted(unknown)}. Choose from {', '.join(M.NAMES)}")
    if R.BACKBONE != "dinov2" and any(k.startswith("cvit_s") for k in METHODS):
        raise SystemExit("cvit_s always starts from DINOv2-S. Run it with the default CD_BACKBONE.")
    n = R.load_notebook("compare", FILES, rates=RATES)
    n["CHECKPOINT"] = os.getenv("CD_CKPT", "0") == "1"
    for seed in n["SEEDS"]:
        data = None
        if R.TILES and set(METHODS)-{"cos", "upper"}:
            data = R.load_subset(n, R.chosen_tiles(n, seed))
            if not data["y"].any():
                raise ValueError(f"Seed {seed}: the {R.TILES} chosen tiles contain no change")
        for name in METHODS:
            if name == "upper":  # the only method that sees target labels
                open_upper(n)
            train(n, seed, name, None if name == "upper" else data)
            gc.collect()
        del data
    splits = R.open_targets(n)
    if "upper" in METHODS:
        open_upper(n)
    table = pd.DataFrame([r for s in n["SEEDS"] for k in METHODS for r in evaluate(n, s, k, splits)])
    show = ["F1", "F1_source_threshold", "AP", "precision", "recall"]
    print(table.groupby(["split", "model"], sort=False)[show].mean().round(2).to_string())
    print("Smoke run finished. The numbers mean nothing." if n["SMOKE"] else "Finished", n["RUN"])


if __name__ == "__main__":
    main()
