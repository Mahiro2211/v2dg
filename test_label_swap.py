"""Checks for label_swap.py on painted images. No weights or downloads. Run: python test_label_swap.py"""
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

import label_swap as L

PAINT = np.array([[20, 60, 160], [150, 140, 130], [90, 160, 70], [20, 80, 30], [200, 80, 60], [240, 200, 40]], np.uint8)


def paint_second(root, pairs, seed, painted=6):
    """Scenes of 64-pixel class blocks. Labels are white where nothing changed, as in SECOND."""
    rng, colours = np.random.default_rng(seed), np.array([(255, 255, 255), *L.SECOND.values()], np.uint8)
    for d in ("im1", "im2", "label1", "label2"):
        (root/d).mkdir(parents=True, exist_ok=True)
    for n in range(pairs):
        a = rng.integers(1, painted+1, (8, 8))
        b = np.where(rng.random((8, 8)) < .4, rng.integers(1, painted+1, (8, 8)), a)
        for t, m in ((1, a), (2, b)):
            big, moved = np.kron(m, np.ones((64, 64), int)), np.kron(a != b, np.ones((64, 64), int)) > 0
            light = rng.integers(-15, 16)  # illumination differs between dates everywhere
            Image.fromarray((PAINT[big-1].astype(int)+light+rng.integers(-6, 7, (512, 512, 1))).clip(0, 255).astype(np.uint8)).save(root/f"im{t}"/f"{n:05d}.png")
            Image.fromarray(colours[np.where(moved, big, 0)]).save(root/f"label{t}"/f"{n:05d}.png")


def colour_embed():
    """Stands in for the encoder: random features of the mean colour of each cell."""
    gen = torch.Generator().manual_seed(0)
    w, c = torch.randn(3, 768, generator=gen)*6, torch.rand(768, generator=gen)*6.28

    def embed(rgb):
        x = torch.from_numpy(rgb.reshape(-1, 32, 8, 32, 8, 3).mean((2, 4))/255).float()
        return F.normalize(torch.cos(x@w+c), dim=-1).half().numpy().reshape(-1, 2, 32, 32, 768)
    return embed


def test_auc():
    rng = np.random.default_rng(0)
    v, y, g = rng.normal(size=300), rng.random(300) < .3, rng.integers(0, 7, 300)
    w = rng.integers(0, 4, (5, 7)).astype(float)
    pairs = (v[y][:, None] > v[~y][None])
    for got, q in zip(L.AUC(v, y, g)(w), w):
        both = q[g[y]][:, None]*q[g[~y]][None]
        assert abs(got-100*(pairs*both).sum()/both.sum()) < 1e-6


def test_labels():
    cls = np.array([[1, 5], [5, 1], [2, 3], [5, 5], [0, 0]], np.uint8)
    assert L.task_label(cls, 5).tolist() == [True, True, False, False, False]
    changed, y = np.array([True, True, True, False, False]), np.array([True, True, False, False, False])
    mixed = L.shuffle_among_changed(y, changed, 0)
    assert mixed.sum() == y.sum() and not mixed[~changed].any()


def test_cells_ignore_the_task():
    v = np.random.default_rng(0).normal(size=(2, 32, 32, 768)).astype(np.float16)
    maps = np.zeros((2, 256, 256), np.uint8)
    maps[0, :64, :64], maps[1, :64, :64] = 2, 5
    maps[:, 128:192, 128:192] = 5  # an old building replaced by a new one: changed, same class
    x, cls, changed = L.choose_cells(v, maps, 6, False, np.random.default_rng(0), 100, 2000)
    assert changed.sum() == 64 and (cls[changed] == [2, 5]).all() and (cls[~changed] == 0).all()
    # 9x9 cells around the first block and 10x10 around the second are not calm
    assert (~changed).sum() <= 1024-81-100 and x.shape == (len(cls), 2, 768)


def test_same_photos_other_label():
    L.STEPS = 400
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        paint_second(root/"data"/"train", 24, 0), paint_second(root/"data"/"test", 16, 1)
        args = SimpleNamespace(data="second", root=root/"data", pairs=0, test_pairs=0, crops=4, seeds=[0, 1], out=root/"out")
        runs, table, note = L.run(args, colour_embed, torch.device("cpu"))
        own = runs[(runs.model == "state") & (runs.trained_on == runs.scored_on)]
        assert own.state_auc.min() > 90 and note["state_follows_label"]
        # "Class c on both dates" is unchanged. Only the equality constraint can express that.
        assert sorted(note["equality_helps"]) == sorted(L.SECOND)
        assert note["changed_pixels_with_same_class_percent"] == 0
        assert {f.name for f in args.out.glob("1*.png")} == {"12_label_swap.png", "13_one_change_many_tasks.png", "14_one_photo_many_states.png"}

        bad = root/"data"/"train"/"label1"/"00000.png"
        Image.fromarray(np.zeros((512, 512), np.uint8)).save(bad)
        try:
            L.read_second(dict(labels=(bad, bad)))
        except SystemExit:
            pass
        else:
            raise AssertionError("class indices must be refused")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name, flush=True)
