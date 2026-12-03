# Human review of the caption dataset

Checks the 277,318 `ok` captions by hand, separately from the model verdicts. The review does not change the dataset.

**Sample.** 300 captions without and 200 with the "suspicious" mark, drawn at random (seed 20261128) and shuffled
(`make_review_sample.py`, `sample_key.json`). `review.html` shows neither the group nor any model verdict.

**Criteria (Yes / No).** (1) the reference answer is stated correctly; (2) the subject and relation of the question are kept;
(3) no fact is added; (4) grammatical; (5) the question can be answered from the image. Correct = (1), (2) and (3).

**Labels (anonymous).** `labels_reviewer1.json`: 500 items (item 330 had been skipped and was
labelled on 1 December 2026, after the other items). `labels_reviewer2_items1-100.json`:
items 1–100, labelled with a separate page that contained no other labels. The four disagreements on whether a caption is
correct (items 22, 37, 38, 56) were resolved in discussion: `labels_adjudicated.json` = reviewer 1 with these items replaced.
The reported rates are computed from the adjudicated labels. Agreement statistics are computed from the
independent labels before discussion.

```
python analyse_review.py --labels labels_reviewer1.json labels_reviewer2_items1-100.json --adjudicated labels_adjudicated.json
```

**Results** (`review_results.md`, all values produced by `analyse_review.py`): semantic error rate of the training captions
1.9% (95% interval 1.3% to 3.3%); strict score (all five criteria) 278/300 and 163/200, weighted 91.5% (88.3% to 93.7%).
Criterion 5 has 650 judgements: 500 by reviewer 1, plus reviewer 2 on items 1–100 and on 50 items of 101–500, so 150 items have
two judgements.

| Criterion, items 1–100 | No, reviewer 1 / 2 | Agreement | Cohen's κ |
|---|--:|--:|--:|
| 1 answer | 0 / 1 | 99% | 0.00 |
| 2 subject and relation | 0 / 1 | 99% | 0.00 |
| 3 no added fact | 4 / 2 | 96% | 0.32 |
| 4 grammatical | 3 / 0 | 97% | 0.00 |
| 5 visually answerable | 14 / 12 | 88% | 0.47 |
| correct (1–3) | 4 / 4 | 96% | 0.48 |

**Second check of criterion 5.** 50 random items of 101–500 (seed 20261203, `visual_check_items.json`), labelled by the
second reviewer for criterion 5 only, with a page that showed no other labels (`labels_reviewer2_visual_check.json`,
`python analyse_visual_check.py`). Not answerable from the image: reviewer 1 3/50 (6%), reviewer 2 4/50 (8%, 95% interval
3.2% to 18.8%); agreement 45/50, κ 0.23, one item marked by both.

κ is unstable here because "No" is rare; where one reviewer gave no "No" at all it is 0 whatever the agreement.
