"""Config, data loading and scoring helpers shared by the captioner scripts."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import yaml

from metrics import answer_hit, compute_caption_metrics, yes_no_polarity

PROJECT_ROOT = Path(__file__).resolve().parent
TOKEN_RE = re.compile(r"[a-z0-9']+")


def tok(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer (same convention as ImageCaptioner/VQA)."""
    return TOKEN_RE.findall(text.lower())


def load_config(path: str) -> Dict[str, Any]:
    """Load training hyperparameters and dataset paths from a YAML file."""
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path_fields(cfg: Dict[str, Any], keys: Iterable[str]) -> None:
    """Expand ``~`` and resolve relative paths against the current working directory."""
    for key in keys:
        value = cfg.get(key)
        if isinstance(value, str) and value:
            cfg[key] = str(Path(value).expanduser().resolve())


def load_qd_json(path: str) -> List[Dict[str, Any]]:
    """QD JSON ro load kon → list sample: image_id, question, caption.

    Format (CaptionGenerator):
        {"annotations": [{"image_id", "question", "caption", ...}, ...]}
    """
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    rows = list(data["annotations"])
    # Finglish: JSON-e jadid (judge) → faghat caption_quality_verdict == "ok"; file-e ghadimi field nadare
    if rows and "caption_quality_verdict" in rows[0]:
        rows = [r for r in rows if r.get("caption_quality_verdict") == "ok"]
    return rows


def snap_row_range(
    rows: List[Dict[str, Any]], row_range: Optional[List[int]]
) -> Optional[Tuple[int, int]]:
    """Finglish — [start, end) ro be marz image_id snap kon (image-disjoint split).

    Rows bayad sorted by image_id bashan (JSON QD hamintore). Har marz jolo mire
    ta yek image beyn do split nashkane; chon train.end va val.start hamoon adad
    hastan, snap yeksan mishe → split ha disjoint.
    """
    if not row_range:
        return None
    start, end = int(row_range[0]), int(row_range[1])

    def _snap(i: int) -> int:
        i = max(0, min(i, len(rows)))
        while 0 < i < len(rows) and int(rows[i]["image_id"]) == int(
            rows[i - 1]["image_id"]
        ):
            i += 1
        return i

    return _snap(start), _snap(end)


def split_rows(cfg: Dict[str, Any], split: str, qd_json: str) -> List[Dict[str, Any]]:
    """Finglish: rows yek split az ``<split>_row_range`` (age nabashe hame rows)."""
    rows = load_qd_json(qd_json)
    rng = snap_row_range(rows, cfg.get(f"{split}_row_range"))
    if rng is not None:
        rows = rows[rng[0] : rng[1]]
    return rows


def assert_disjoint_splits(cfg: Dict[str, Any]) -> None:
    """Finglish — leakage check: image_id haye train/val/test nabayad overlap dashte bashan."""
    if not cfg.get("train_row_range"):
        return
    ids = {}
    for split in ("train", "val", "test"):
        if cfg.get(f"{split}_row_range"):
            rows = split_rows(cfg, split, cfg["train_captions_json"])
            ids[split] = {int(r["image_id"]) for r in rows}
            print(f"split={split} rows={len(rows)} images={len(ids[split])}")
    names = list(ids)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            inter = ids[a] & ids[b]
            if inter:
                raise ValueError(f"Image leakage {a}/{b}: {len(inter)} shared images")


def set_seed(seed: int) -> None:
    """Fix RNG seeds for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def score_block(
    hyps: List[List[str]], samples: List[Dict[str, Any]]
) -> Dict[str, float]:
    """Finglish: caption metric + AnswerHit roye yek zir-majmooe."""
    refs = [[tok(s["caption"])] for s in samples]
    out = compute_caption_metrics(hyps, refs)
    out.update(answer_hit(hyps, [tok(s["answer"]) for s in samples]))
    out.update(yes_no_polarity(hyps, [tok(s["answer"]) for s in samples]))
    out["n"] = float(len(samples))
    return out
