"""Bottom-up region features (Faster R-CNN, Visual Genome): 36 detections + their mean, 2048-D each."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image

from qd_data import PROJECT_ROOT

Batch = Tuple[List[torch.Tensor], List[torch.Tensor]]


def build_butd(cfg, device):
    import numpy as np

    from models.third_party.butd.modeling_frcnn import GeneralizedRCNN
    from models.third_party.butd.processing_image import Preprocess
    from models.third_party.butd.utils import Config

    wdir = Path(cfg.get("visual_model", "outputs/butd_weights"))
    if not wdir.is_absolute():
        wdir = PROJECT_ROOT / wdir
    fcfg = Config(Config.load_yaml(wdir / "config.yaml"))
    fcfg.MODEL.DEVICE = str(device)
    model = GeneralizedRCNN(fcfg)
    model.load_state_dict(torch.load(wdir / "pytorch_model.bin", map_location="cpu", weights_only=True))
    model.to(device).eval()
    prep = Preprocess(fcfg)
    k = int(cfg["max_regions"]) - 1  # Finglish: token-e akhar = global

    @torch.no_grad()
    def run(imgs: List[Image.Image]) -> Batch:
        # Finglish: Preprocess HWC BGR 0..255 mikhad (caffe format), resize min 800 / max 1333
        x = [torch.from_numpy(np.asarray(im)[:, :, ::-1].copy()).float() for im in imgs]
        images, sizes, scales = prep(x)
        out = model(images, sizes, scales_yx=scales, padding="max_detections", max_detections=k,
                    return_tensors="pt")
        feats, boxes = [], []
        full = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=device)
        for f, b, n in zip(out["roi_features"], out["normalized_boxes"], out["preds_per_image"].tolist()):
            f, b = f[:n].to(device), b[:n].to(device).float().clamp(0, 1)
            feats.append(torch.cat([f, f.mean(0, keepdim=True)]))
            boxes.append(torch.cat([b, full]))
        return feats, boxes

    return run
