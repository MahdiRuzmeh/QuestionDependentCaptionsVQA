"""End-to-end inference time on 1,000 fixed test2015 questions and exact parameter counts (paper, Table 15).

Three systems (no captions, generic captions, question-dependent captions), one GPU, the same questions and batch size.
Stages are timed separately, after a warm-up, and repeated; model loading is not included, image reading is:
  regions   BUTD Faster R-CNN, once per distinct image (all systems)
  generic   BLIP-Large as released, once per distinct image, prefix "a picture of", beam 3
  qd        fold captioner (image_id mod 2), once per question, beam 3
  vqa       MCAN, per question; the 2-seed ensemble runs two models on the same regions and captions

Finglish: vazn-e VQA roye zaman asar nadare (token ha hamishe ta 14/24 pad mishan) → MCAN ba hamoon size (vocab az
tedad-e param-e vaghei hesab mishe) va vazn-e random. BLIP vaghei-e, chon tool-e caption roye zaman asar dare.

    python scripts/time_inference.py --questions <test2015 q.json> --images-dir <test2015> \
        --fold0 <b_blip_fold0_large/best.pt> --fold1 <b_blip_fold1_large/best.pt> --out timing.json
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

VQA = Path(__file__).resolve().parents[1]
CAP = VQA.parent / "ImageCaptioner"
sys.path[:0] = [str(VQA), str(CAP)]

# Finglish: param haye run haye final (results.json: params_M) — vocab az hamin hesab va check mishe
FINAL_PARAMS = {"baseline": 56_459_466, "generic": 58_219_962, "qd": 58_769_862}
N_ANSWERS = 3148


def count(m, trainable: bool = False) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable)


class PathImages(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return Image.open(self.paths[i]).convert("RGB"), i


class BlipRows(Dataset):
    """Finglish: hamoon preprocess-e captioner (QdBlipDataset.tf), prompt ids amade."""

    def __init__(self, tf, paths, prompts, sep):
        self.tf, self.paths, self.prompts, self.sep = tf, paths, prompts, sep

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return {"pixel_values": self.tf(Image.open(self.paths[i]).convert("RGB")), "prompt": self.prompts[i],
                "caption": [self.sep], "idx": i}


def unzip(batch):
    return [x[0] for x in batch], [x[1] for x in batch]


def word_ids(text: str, n: int):
    """Finglish: faghat baraye zaman — id-e vaghei lazem nist (embedding lookup zaman-e yeksan dare)."""
    ids = [1 + sum(ord(c) * 31 ** k for k, c in enumerate(w)) % 9000 for w in text.lower().replace("?", "").split()][:n]
    return ids + [0] * (n - len(ids))


def build_mcan(cls, kind: str, device):
    kw = dict(use_caption=kind != "baseline")
    extra = FINAL_PARAMS[kind] - count(cls(2, N_ANSWERS, **kw))
    assert extra > 0 and extra % 300 == 0, f"{kind}: {extra} is not a multiple of the word dimension"
    m = cls(2 + extra // 300, N_ANSWERS, **kw)
    assert count(m) == FINAL_PARAMS[kind]
    return m.to(device).eval()


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--questions", required=True)
    p.add_argument("--images-dir", required=True)
    p.add_argument("--prefix", default="COCO_test2015_")
    p.add_argument("--fold0", required=True)
    p.add_argument("--fold1", required=True)
    p.add_argument("--config", default=str(CAP / "configs/blip_large_fold.yaml"))
    p.add_argument("--blip-model", help="override (local test only)")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    import transformers
    from butd import build_butd
    from models_vqa import MCANVQA
    from train_blip import LengthBucketSampler, QdBlipDataset, build_model, collate_gen

    device = torch.device(args.device)
    cuda = device.type == "cuda"
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cfg["train_images_dir"] = args.images_dir
    if args.blip_model:
        cfg["blip_model"] = args.blip_model
    beam, max_new = 3, int(cfg.get("max_caption_tokens", 32))

    qs = json.loads(Path(args.questions).read_text(encoding="utf-8"))["questions"]
    qs = sorted(qs, key=lambda q: q["question_id"])
    qs = sorted(random.Random(args.seed).sample(qs, args.n), key=lambda q: q["question_id"])
    img_ids = sorted({q["image_id"] for q in qs})
    row = {i: k for k, i in enumerate(img_ids)}
    print(f"{len(qs)} questions on {len(img_ids)} images", flush=True)

    def path(i):
        return Path(args.images_dir) / f"{args.prefix}{i:012d}.jpg"

    def amp():
        return torch.autocast(device.type, dtype=torch.float16, enabled=cuda)

    sec = {}

    def timed(fn):
        if cuda:
            torch.cuda.synchronize(device)
        t = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize(device)
        return time.perf_counter() - t

    def measure(name, fn, warm):
        warm()
        sec[name] = [timed(fn) for _ in range(args.repeats)]
        print(f"{name:22s} {statistics.mean(sec[name]):8.2f} s  (runs: {', '.join(f'{x:.2f}' for x in sec[name])})", flush=True)

    # ---- regions (batch 1, mesl-e extract_images_packed.py)
    run = build_butd({"max_regions": 37, "visual_model": str(CAP / "outputs/butd_weights")}, device)
    inner = getattr(run, "__wrapped__", run)  # torch.no_grad wrapper
    detector = inner.__closure__[inner.__code__.co_freevars.index("model")].cell_contents
    params = {"butd_detector": count(detector)}
    feats = {}

    def regions(ids):
        dl = DataLoader(PathImages([path(i) for i in ids]), batch_size=1, num_workers=args.num_workers, collate_fn=unzip)
        for imgs, idx in dl:
            f, _ = run(imgs)
            feats[ids[idx[0]]] = f[0][:37].half().cpu()

    measure("regions", lambda: regions(img_ids), lambda: regions(img_ids[:8]))
    del run, inner, detector
    reg = torch.zeros(len(img_ids), 37, 2048, dtype=torch.float16)
    for i, f in feats.items():
        reg[row[i], : f.size(0)] = f

    # ---- captions
    out = {}

    def captions(model, tok, ds, keys):
        sampler = LengthBucketSampler([len(x) for x in ds.prompts], args.batch)
        for b in DataLoader(ds, batch_sampler=sampler, num_workers=args.num_workers, collate_fn=collate_gen):
            with amp():
                ids = model.generate(b["pixel_values"].to(device), b["input_ids"].to(device), beam, max_new)
            for i, s in zip(b["idx"].tolist(), ids.tolist()):
                out[keys[i]] = tok.decode(s, skip_special_tokens=True).strip()

    def caption_stage(name, model, tok, ds, keys):
        small = BlipRows(ds.tf, ds.paths[: args.batch], ds.prompts[: args.batch], ds.sep)
        measure(name, lambda: captions(model, tok, ds, keys), lambda: captions(model, tok, small, keys))

    def encode(model, tok, questions):
        return QdBlipDataset([{"question": q, "caption": ""} for q in questions], cfg, tok, model.bos, model.sep)

    model, tok = build_model(cfg, device)
    model.eval()
    params["blip_captioner"] = {"total_unique": count(model), "image_encoder": count(model.blip.vision_model),
                                "text_decoder": count(model.blip.text_decoder), "trained_in_fine_tuning": count(model, True)}
    print(params, flush=True)
    prompt = [model.bos] + tok.encode("a picture of", add_special_tokens=False)
    ds = BlipRows(encode(model, tok, []).tf, [path(i) for i in img_ids], [prompt] * len(img_ids), model.sep)
    caption_stage("caption_generic", model, tok, ds, [f"g{i}" for i in img_ids])
    del model
    for k, ck in ((0, args.fold0), (1, args.fold1)):
        state = torch.load(ck, map_location="cpu", weights_only=False)["model"] if ck != "none" else None
        model, tok = build_model(cfg, device, state)
        model.eval()
        part = [q for q in qs if q["image_id"] % 2 == k]
        enc = encode(model, tok, [q["question"] for q in part])
        ds = BlipRows(enc.tf, [path(q["image_id"]) for q in part], enc.prompt_ids, model.sep)
        caption_stage(f"caption_qd_fold{k}", model, tok, ds, [q["question_id"] for q in part])
        del model
    sec["caption_qd"] = [a + b for a, b in zip(sec["caption_qd_fold0"], sec["caption_qd_fold1"])]

    # ---- VQA
    img_row = torch.tensor([row[q["image_id"]] for q in qs])
    q_tok = torch.tensor([word_ids(q["question"], 14) for q in qs])
    cap = {"baseline": torch.zeros(len(qs), 24, dtype=torch.long),
           "generic": torch.tensor([word_ids(out[f"g{q['image_id']}"] or "a", 24) for q in qs]),
           "qd": torch.tensor([word_ids(out[q["question_id"]] or "a", 24) for q in qs])}
    for kind in ("baseline", "generic", "qd"):
        nets = [build_mcan(MCANVQA, kind, device) for _ in range(2)]
        params[f"vqa_{kind}"] = count(nets[0])

        def vqa(n_models):
            for s in range(0, len(qs), args.batch):
                j = slice(s, s + args.batch)
                b = {"q": q_tok[j].to(device), "regions": reg[img_row[j]].to(device), "cap": cap[kind][j].to(device)}
                with amp():
                    pr = sum(torch.sigmoid(net(b).float()) for net in nets[:n_models])
                pr.argmax(-1).cpu()

        for mode, n_models in (("single", 1), ("ensemble", 2)):
            measure(f"vqa_{kind}_{mode}", lambda: vqa(n_models), lambda: vqa(n_models))
        del nets

    m = {k: statistics.mean(v) for k, v in sec.items()}
    cap_secs = {"baseline": 0.0, "generic": m["caption_generic"], "qd": m["caption_qd"]}
    total = {kind: {mode: round(1000 / len(qs) * (m["regions"] + c + m[f"vqa_{kind}_{mode}"]), 2)
                    for mode in ("single", "ensemble")} for kind, c in cap_secs.items()}
    res = {"setting": {"gpu": torch.cuda.get_device_name(device) if cuda else platform.processor(), "gpus_used": 1,
                       "questions": len(qs), "images": len(img_ids), "batch": args.batch, "beam": beam,
                       "repeats": args.repeats, "seed": args.seed,
                       "precision": "fp16 autocast (captioner, VQA); detector fp32, batch 1",
                       "torch": torch.__version__, "transformers": transformers.__version__,
                       "python": platform.python_version(),
                       "note": "seconds; model loading excluded, image reading included; VQA models: real sizes, random weights"},
           "seconds_per_stage": {k: {"mean": round(v, 3), "runs": [round(x, 3) for x in sec[k]]} for k, v in m.items()},
           "seconds_per_1000_questions_end_to_end": total, "parameters": params,
           "question_ids": [q["question_id"] for q in qs]}
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("question_ids", "seconds_per_stage")}, indent=1))
    print("examples (question, QD, generic):", [(q["question"], out[q["question_id"]], out[f"g{q['image_id']}"]) for q in qs[:3]])
    print("TIMING_DONE ->", args.out)


if __name__ == "__main__":
    main()
