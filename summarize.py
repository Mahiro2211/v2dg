"""Collect finished run_state.py and run_compare.py runs. Reads files only, no GPU, no images.

    python summarize.py                  # ./ch_state/full
    python summarize.py /path/ch_state   # another output root

Rows are compared within one encoder and one number of labelled tiles, on the same seeds and
crops. If a method was run with several rates, the one with the best source validation F1 is
kept. Target numbers are never used for that choice.
"""
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["F1", "F1_source_threshold", "AP"]
KEY = ["backbone", "tiles", "model"]
OURS = "M2"


def collect(root):
    rows = []
    for file in sorted(root.glob("*/config.json")):
        run = file.parent
        if not run.name.startswith(("state_", "compare_")):
            continue
        backbone = json.loads(file.read_text()).get("backbone", "dinov2")
        if (run/"metrics_by_seed.csv").is_file():
            part = pd.read_csv(run/"metrics_by_seed.csv", encoding="utf-8-sig").to_dict("records")
            rows += [dict(r, folder=str(run/f"seed_{r['seed']}")) for r in part]
        for f in sorted(run.glob("seed_*/*/metrics.json")):
            rows += [dict(r, folder=str(f.parent)) for r in json.loads(f.read_text())]
        for r in rows:
            r.setdefault("backbone", backbone)
            r.setdefault("run", run.name)
    if not rows:
        raise SystemExit(f"No finished run below {root}")
    table = pd.DataFrame(rows)
    if "trainable" not in table:
        table["trainable"] = np.nan
    old = table.trainable.isna()  # runs from before this column existed
    table.loc[old, "trainable"] = np.where(table[old].model == "F2", 115154, 114385)
    table.loc[table.model == "upper", "tiles"] = 0  # trained on the target, same for every source subset
    return table


def choose(table):
    """One run per method: most seeds first, then source validation F1."""
    held = table[table.split.isin(["val", "upval"])]
    score = held.groupby([*KEY, "run"]).agg(seeds=("seed", "nunique"), val=("F1", "mean")).reset_index()
    score = score.sort_values(["seeds", "val"], ascending=False)
    repeated = score[score.duplicated(KEY, keep=False)]
    if len(repeated):
        print("Several runs of one method. The first of each is kept:\n", repeated.round(2).to_string(index=False), "\n", sep="")
    return table.merge(score.drop_duplicates(KEY)[[*KEY, "run"]], on=[*KEY, "run"])


@lru_cache(None)
def crops(folder, split):
    return pd.read_csv(Path(folder)/f"crops_{split}.csv.gz")


def blocks(row):
    c = crops(row.folder, row.split)
    c = c[c.model == row.model]
    return c.groupby("block")[["TP", "FP", "FN"]].sum().sort_index(), frozenset(c.id)


def f1(x):
    tp, fp, fn = np.moveaxis(x, -1, 0)
    return 200*tp/np.maximum(1, 2*tp+fp+fn)


def paired(a, b, draws=2000):
    """a minus b on shared seeds. The interval resamples image blocks and seeds together."""
    seeds = sorted(set(a.seed) & set(b.seed))
    if not seeds:
        return None
    a, b = [x.set_index("seed").loc[seeds].reset_index() for x in (a, b)]
    counts = []
    for x, y in zip(a.itertuples(), b.itertuples()):
        (ca, ia), (cb, ib) = blocks(x), blocks(y)
        if ia != ib:
            raise ValueError(f"{x.model} and {y.model} were not evaluated on the same crops of {x.split}")
        counts.append((ca.to_numpy(float), cb.loc[ca.index].to_numpy(float)))
    rng, n, k = np.random.default_rng(20261229), len(counts[0][0]), len(seeds)
    w = rng.multinomial(n, [1/n]*n, size=draws)
    sw = rng.multinomial(k, [1/k]*k, size=draws)/k
    gain = np.stack([f1(w@x)-f1(w@y) for x, y in counts], 1)
    lo, hi = np.quantile((sw*gain).sum(1), [.025, .975])
    d = a[METRICS]-b[METRICS]
    return dict(seeds=k, wins=int((d.F1_source_threshold > 0).sum()), **{f"d_{m}": d[m].mean() for m in METRICS},
                F1_lo=lo, F1_hi=hi)


def contrasts(names):
    """(kind, method, reference). `plug-in` isolates recombination: same detector with and without it."""
    out = [("plug-in", a, b) for a, b in (("M2", "L2"), ("M0", "L0"))]
    out += [("plug-in", k, k.removesuffix("_mix")) for k in names if k.endswith("_mix")]
    out += [("versus", OURS, k) for k in names if k not in (OURS, "L2", "F2", "upper") and not k.endswith("_mix")]
    out += [("versus", "L2", "L0")]
    return [(kind, a, b) for kind, a, b in out if a in names and b in names]


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else os.getenv("CD_L_OUT", "./ch_state")).expanduser()
    root = root/("smoke" if os.getenv("CD_SMOKE", "0") == "1" else "full")
    table = choose(collect(root))
    pd.set_option("display.width", 200)

    group = table.groupby(["split", *KEY], sort=False)
    methods = group.agg(seeds=("seed", "nunique"), trainable=("trainable", "first"),
                        **{f"{m}_{s}": (m, s) for m in METRICS for s in ("mean", "std")}).reset_index()
    methods.to_csv(root/"summary_methods.csv", index=False)

    deltas, gaps = [], []
    for (split, backbone, tiles), part in table.groupby(["split", "backbone", "tiles"], sort=False):
        by = dict(list(part.groupby("model")))
        for kind, a, b in contrasts(list(by)):
            d = paired(by[a], by[b])
            if d:
                deltas.append(dict(split=split, backbone=backbone, tiles=tiles, kind=kind, contrast=f"{a}-{b}", **d))
        top = table[(table.split == split) & (table.backbone == backbone) & (table.model == "upper")]
        if len(top) and "L0" in by and tiles:
            for m in ("AP", "F1_source_threshold"):
                low, high = by["L0"][m].mean(), top[m].mean()
                for k in by:
                    if k not in ("L0", "cos"):
                        share = 100*(by[k][m].mean()-low)/(high-low) if high > low else np.nan
                        gaps.append(dict(split=split, backbone=backbone, tiles=tiles, metric=m, model=k, L0=low, upper=high, closed_pct=share))
    show = [s for s in table.split.unique() if s not in ("val", "upval")]
    print(methods[methods.split.isin(show)].round(2).to_string(index=False))
    for name, rows in (("summary_deltas", deltas), ("summary_gap", gaps)):
        if rows:
            out = pd.DataFrame(rows)
            out.to_csv(root/f"{name}.csv", index=False)
            print(f"\n{name}\n", out[out.split.isin(show)].round(2).to_string(index=False), sep="")
    if table.seed.nunique() < 3:
        print("\nFewer than three seeds: the intervals say little about training noise.")
    print("\nSaved in", root)


if __name__ == "__main__":
    main()
