"""Second check of criterion 5 (visual answerability): 50 random items of 101-500, labelled by the second reviewer.

    python analyse_visual_check.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def wilson(k: int, n: int, z: float = 1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    spec = json.loads((HERE / "visual_check_items.json").read_text(encoding="utf-8"))
    items = spec["items"]
    a = json.loads((HERE / "labels_reviewer1.json").read_text(encoding="utf-8"))["labels"]
    b = json.loads((HERE / "labels_reviewer2_visual_check.json").read_text(encoding="utf-8"))["labels"]
    assert sorted(int(i) for i in b) == items
    x = [a[str(i)]["visual"] for i in items]
    y = [b[str(i)]["visual"] for i in items]
    n = len(items)
    m = {f"{u}{v}": sum((p, q) == (u, v) for p, q in zip(x, y)) for u in (1, 0) for v in (1, 0)}
    po = (m["11"] + m["00"]) / n
    p1, p2 = sum(x) / n, sum(y) / n
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    res = {"seed": spec["seed"], "n": n, "matrix_reviewer1_reviewer2": m, "agreement": po, "kappa": (po - pe) / (1 - pe),
           "positive_agreement": 2 * m["11"] / (2 * m["11"] + m["10"] + m["01"]),
           "negative_agreement": 2 * m["00"] / (2 * m["00"] + m["10"] + m["01"]),
           "not_answerable_rate": {"reviewer1": wilson(n - sum(x), n), "reviewer2": wilson(n - sum(y), n)},
           "not_answerable_items": {"reviewer1": [i for i, v in zip(items, x) if v == 0], "reviewer2": [i for i, v in zip(items, y) if v == 0]}}
    (HERE / "visual_check_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
