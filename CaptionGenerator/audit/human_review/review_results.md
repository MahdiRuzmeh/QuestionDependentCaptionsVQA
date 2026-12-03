# Human review of the question-dependent captions

Sample: {'unflagged': 300, 'flagged': 200} from population {'unflagged': 247474, 'flagged': 29844} (seed 20261128); complete items 500, missing 0 [].

| Criterion | Unflagged: rate [95% CI] (k/n) | Flagged: rate [95% CI] (k/n) | Weighted population rate [95% CI] |
|---|---|---|---|
| 1 answer stated correctly | 99.7 [98.1, 99.9] (299/300) | 99.5 [97.2, 99.9] (199/200) | 99.6 [98.3, 99.9] |
| 2 subject and relation kept | 99.7 [98.1, 99.9] (299/300) | 96.5 [93.0, 98.3] (193/200) | 99.3 [97.9, 99.6] |
| 3 no added fact | 100.0 [98.7, 100.0] (300/300) | 86.0 [80.5, 90.1] (172/200) | 98.5 [97.2, 98.9] |
| 4 grammatical | 98.3 [96.2, 99.3] (295/300) | 98.0 [95.0, 99.2] (196/200) | 98.3 [96.3, 99.2] |
| 5 visually answerable | 94.7 [91.5, 96.7] (284/300) | 96.5 [93.0, 98.3] (193/200) | 94.9 [92.0, 96.7] |
| semantically correct (1 and 2 and 3) | 99.7 [98.1, 99.9] (299/300) | 85.5 [80.0, 89.7] (171/200) | 98.1 [96.7, 98.7] |
| strict (all five criteria) | 92.7 [89.1, 95.1] (278/300) | 81.5 [75.5, 86.3] (163/200) | 91.5 [88.3, 93.7] |

**Estimated caption error rate of the training data** (1 − correct, weights 247474/277318 and 29844/277318): **1.9%** [1.3, 3.3].

No counts by position in the (random) item order:

| Items | n | 1 answer stated correctly | 2 subject and relation kept | 3 no added fact | 4 grammatical | 5 visually answerable | semantically correct (1 and 2 and 3) | strict (all five criteria) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 1-100 | 100 | 0 | 0 | 5 | 3 | 14 | 5 | 22 |
| 101-200 | 100 | 0 | 1 | 5 | 1 | 3 | 5 | 8 |
| 201-300 | 100 | 0 | 0 | 4 | 3 | 0 | 4 | 7 |
| 301-400 | 100 | 1 | 4 | 7 | 2 | 3 | 8 | 12 |
| 401-500 | 100 | 1 | 3 | 7 | 0 | 3 | 8 | 10 |

Agreement on the overlap items, labels before any discussion. Positive/negative agreement = 2·YY/(2·YY+YN+NY) and 2·NN/(2·NN+YN+NY).

| Criterion | Overlap items | Yes/Yes | Yes/No | No/Yes | No/No | Agreement | Cohen's kappa | Positive | Negative | Disagreements |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|
| 1 answer stated correctly | 100 | 99 | 1 | 0 | 0 | 99.0% | 0.00 | 99.5% | 0.0% | 78 |
| 2 subject and relation kept | 100 | 99 | 1 | 0 | 0 | 99.0% | 0.00 | 99.5% | 0.0% | 22 |
| 3 no added fact | 100 | 95 | 1 | 3 | 1 | 96.0% | 0.32 | 97.9% | 33.3% | 37, 38, 56, 78 |
| 4 grammatical | 100 | 97 | 0 | 3 | 0 | 97.0% | 0.00 | 98.5% | 0.0% | 7, 36, 53 |
| 5 visually answerable | 100 | 81 | 5 | 7 | 7 | 88.0% | 0.47 | 93.1% | 53.8% | 34, 43, 54, 56, 69, 73, 74, 77, 82, 85, 87, 96 |
| semantically correct (1 and 2 and 3) | 100 | 94 | 2 | 2 | 2 | 96.0% | 0.48 | 97.9% | 50.0% | 22, 37, 38, 56 |
| strict (all five criteria) | 100 | 73 | 6 | 11 | 10 | 83.0% | 0.44 | 89.6% | 54.1% | 7, 22, 34, 36, 37, 38, 43, 53, 54, 69, 73, 74, 77, 82, 85, 87, 96 |

**Judgements of criterion 5 (visually answerable).** 500 items by reviewer 1; two judgements for 150 items: items 1–100 (all five criteria, both reviewers) and 50 random items of 101–500 (criterion 5 only, reviewer 2, seed 20261203; `analyse_visual_check.py`). In total 650 judgements of criterion 5 on 500 items. The 50-item check is reported separately and is not merged into the rates above: agreement 90%, kappa 0.23, positive 94.6%, negative 28.6%.
