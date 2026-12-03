"""Analyse the human review: rates per criterion and group (95% Wilson intervals), the population-weighted error
rate, and agreement between two reviewers on the overlap items (Cohen's kappa).

A caption counts as CORRECT when criteria 1-3 all hold (answer stated correctly, subject/relation kept, no added
fact). Grammar (4) and visual answerability (5) are reported separately.

    python audit/human_review/analyse_review.py --labels review_labels_A.json [review_labels_B.json] \
        [--adjudicated review_labels_final.json]
The primary labels are the adjudicated file if given, else the first reviewer's file.
Output: review_results.md / review_results.json next to this script.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CRIT = ["answer", "subject", "facts", "grammar", "visual"]
NAMES = {"answer": "1 answer stated correctly", "subject": "2 subject and relation kept", "facts": "3 no added fact",
         "grammar": "4 grammatical", "visual": "5 visually answerable", "correct": "semantically correct (1 and 2 and 3)",
         "strict": "strict (all five criteria)"}
SCORES = ["correct", "strict"]  # Finglish: semantic = 1-3; strict = har panj meyar


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def complete(lab):
    return all(lab.get(c) in (0, 1) for c in CRIT)


def with_correct(lab):
    return {**lab, "correct": int(lab["answer"] == 1 and lab["subject"] == 1 and lab["facts"] == 1),
            "strict": int(all(lab[c] == 1 for c in CRIT))}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--adjudicated")
    args = p.parse_args()
    key = json.loads((HERE / "sample_key.json").read_text(encoding="utf-8"))
    meta, group = key["meta"], {k["item"]: k["group"] for k in key["items"]}
    files = [json.loads(Path(f).read_text(encoding="utf-8")) for f in args.labels]
    primary = json.loads(Path(args.adjudicated).read_text(encoding="utf-8")) if args.adjudicated else files[0]
    labs = {int(i): with_correct(l) for i, l in primary["labels"].items() if complete(l)}
    missing = len(group) - len(labs)

    res = {"meta": meta, "complete_items": len(labs), "missing_items": missing,
           "groups": {}, "weighted": {}, "agreement": {}}
    pop = meta["population"]
    total = sum(pop.values())
    for c in CRIT + SCORES:
        res["groups"][c] = {}
        for g in ("unflagged", "flagged"):
            vals = [l[c] for i, l in labs.items() if group[i] == g]
            res["groups"][c][g] = dict(zip(("rate", "lo", "hi"), wilson(sum(vals), len(vals)))) | {"n": len(vals), "k": sum(vals)}
        # population-weighted rate: e = sum_g (N_g / N) e_g ; MOVER interval from the two Wilson intervals
        # (a normal approximation is not usable here: one group has rates of 99.7-100%)
        est, dlo, dhi = 0.0, 0.0, 0.0
        for g in ("unflagged", "flagged"):
            r = res["groups"][c][g]
            if r["n"]:
                w = pop[g] / total
                est += w * r["rate"]
                dlo += (w * (r["rate"] - r["lo"])) ** 2
                dhi += (w * (r["hi"] - r["rate"])) ** 2
        res["weighted"][c] = {"rate": est, "lo": est - math.sqrt(dlo), "hi": est + math.sqrt(dhi)}

    # the item order is random, so the No counts should not depend on the position
    blocks = [(1, 100), (101, 200), (201, 300), (301, 400), (401, 500)]
    res["order"] = {f"{a}-{b}": {"n": sum(a <= i <= b for i in labs), **{c: sum(1 - l[c] for i, l in labs.items() if a <= i <= b)
                                 for c in CRIT + SCORES}} for a, b in blocks}

    if len(files) > 1:
        a = {int(i): l for i, l in files[0]["labels"].items() if complete(l)}
        b = {int(i): l for i, l in files[1]["labels"].items() if complete(l)}
        both = sorted(set(a) & set(b))
        for c in CRIT + SCORES:
            x = [with_correct(a[i])[c] for i in both]
            y = [with_correct(b[i])[c] for i in both]
            res["agreement"][c] = {"n": len(both), "agree": sum(u == v for u, v in zip(x, y)) / max(1, len(both)),
                                   "kappa": kappa(x, y),
                                   "matrix": {f"{u}{v}": sum((p, q) == (u, v) for p, q in zip(x, y)) for u in (1, 0) for v in (1, 0)},
                                   "positive_agreement": 2 * sum(u == v == 1 for u, v in zip(x, y)) / max(1, sum(x) + sum(y)),
                                   "negative_agreement": (2 * sum(u == v == 0 for u, v in zip(x, y)) / (2 * len(x) - sum(x) - sum(y))
                                                          if 2 * len(x) - sum(x) - sum(y) else None),
                                   "disagreements": [i for i, u, v in zip(both, x, y) if u != v]}

    L = ["# Human review of the question-dependent captions", "",
         f"Sample: {meta['sample']} from population {pop} (seed {meta['seed']}); complete items {len(labs)}, "
         f"missing {missing} {[i for i in sorted(group) if i not in labs]}.", "",
         "| Criterion | Unflagged: rate [95% CI] (k/n) | Flagged: rate [95% CI] (k/n) | Weighted population rate [95% CI] |",
         "|---|---|---|---|"]
    for c in CRIT + SCORES:
        u, f, w = res["groups"][c]["unflagged"], res["groups"][c]["flagged"], res["weighted"][c]
        L.append(f"| {NAMES[c]} | {100*u['rate']:.1f} [{100*u['lo']:.1f}, {100*u['hi']:.1f}] ({u['k']}/{u['n']}) | "
                 f"{100*f['rate']:.1f} [{100*f['lo']:.1f}, {100*f['hi']:.1f}] ({f['k']}/{f['n']}) | "
                 f"{100*w['rate']:.1f} [{100*w['lo']:.1f}, {100*w['hi']:.1f}] |")
    e = res["weighted"]["correct"]
    L += ["", f"**Estimated caption error rate of the training data** (1 − correct, weights {pop['unflagged']}/{total} and "
          f"{pop['flagged']}/{total}): **{100*(1-e['rate']):.1f}%** [{100*(1-e['hi']):.1f}, {100*(1-e['lo']):.1f}]."]
    L += ["", "No counts by position in the (random) item order:", "",
          "| Items | n | " + " | ".join(NAMES[c] for c in CRIT + SCORES) + " |", "|---|--:|" + "--:|" * len(CRIT + SCORES)]
    for b, o in res["order"].items():
        L.append(f"| {b} | {o['n']} | " + " | ".join(str(o[c]) for c in CRIT + SCORES) + " |")
    if res["agreement"]:
        L += ["", "Agreement on the overlap items, labels before any discussion. Positive/negative agreement = 2·YY/(2·YY+YN+NY) and 2·NN/(2·NN+YN+NY).", "",
              "| Criterion | Overlap items | Yes/Yes | Yes/No | No/Yes | No/No | Agreement | Cohen's kappa | Positive | Negative | Disagreements |",
              "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|"]
        for c, a in res["agreement"].items():
            L.append(f"| {NAMES[c]} | {a['n']} | {a['matrix']['11']} | {a['matrix']['10']} | {a['matrix']['01']} | {a['matrix']['00']} | {100*a['agree']:.1f}% | {a['kappa']:.2f} | {100*a['positive_agreement']:.1f}% | {'–' if a['negative_agreement'] is None else f"{100*a['negative_agreement']:.1f}%"} | {', '.join(map(str, a['disagreements'][:20]))} |")
    vc = HERE / "visual_check_results.json"
    if vc.exists():
        v = json.loads(vc.read_text(encoding="utf-8"))
        L += ["", "**Judgements of criterion 5 (visually answerable).** 500 items by reviewer 1; two judgements for 150 items: "
              f"items 1–100 (all five criteria, both reviewers) and {v['n']} random items of 101–500 (criterion 5 only, reviewer 2, seed "
              f"{v['seed']}; `analyse_visual_check.py`). In total 650 judgements of criterion 5 on 500 items. The {v['n']}-item check is "
              "reported separately and is not merged into the rates above: agreement "
              f"{100*v['agreement']:.0f}%, kappa {v['kappa']:.2f}, positive {100*v['positive_agreement']:.1f}%, negative {100*v['negative_agreement']:.1f}%."]
    (HERE / "review_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / "review_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
