"""ViT-B encoders that all turn a 256x256 crop into the same 32x32x768 grid.

Only the encoder changes between runs. Detector, losses and schedule stay as they are.
Weights come from $CD_WEIGHTS/<timm id>.safetensors if that file exists, else from timm.
"""
import hashlib
import os
from pathlib import Path

import timm

ZOO = {
    "dinov2": ("vit_base_patch14_reg4_dinov2.lvd142m", 448),
    "dinov3": ("vit_base_patch16_dinov3.lvd1689m", 512),
    "clip": ("vit_base_patch16_clip_224.openai", 512),
    "mae": ("vit_base_patch16_224.mae", 512),
    "sup": ("vit_base_patch16_224.augreg_in21k", 512),  # supervised on ImageNet-21k
}


def load(model_id, file=None, **kwargs):
    if file is None and os.getenv("CD_WEIGHTS"):
        path = Path(os.environ["CD_WEIGHTS"]).expanduser()/f"{model_id}.safetensors"
        file = path if path.is_file() else None
    if file is not None:
        # Not resolve(): a link into the Hugging Face cache would lose its .safetensors suffix.
        kwargs["pretrained_cfg_overlay"] = {"file": str(Path(file).absolute())}
    return timm.create_model(model_id, pretrained=True, num_classes=0, **kwargs)


def weight_sha(model):
    h = hashlib.sha256()
    for k, t in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def set_model(n, name):
    """After cell local-03. The cache key contains both values, so features never mix."""
    n["MODEL_ID"], n["SCALE"] = ZOO[name]


def install(n, name):
    """After cell local-09. The default encoder keeps the notebook's own loader and hash."""
    def fresh():
        if name == "dinov2":
            n["ensure_weight"]()
        net = load(n["MODEL_ID"], n["DINO_FILE"] if name == "dinov2" else None, img_size=n["SCALE"])
        assert net.embed_dim == n["DIM"] and n["SCALE"]//net.patch_embed.patch_size[0] == n["GRID"]
        return net

    def frozen():
        if n["BACKBONE"] is None:
            n["BACKBONE"] = fresh().eval().requires_grad_(False).to(n["DEVICE"])
        return n["BACKBONE"]

    n["fresh_vit"] = fresh
    if name != "dinov2":
        n["backbone"] = frozen
        n["DINO_SHA"] = weight_sha(frozen())
