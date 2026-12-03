# Human review of the question-dependent captions

Sample: {'unflagged': 300, 'flagged': 200} from population {'unflagged': 247474, 'flagged': 29844} (seed 20261128); complete items 500, missing 0 [].

| Criterion | Unflagged: rate [95% CI] (k/n) | Flagged: rate [95% CI] (k/n) | Weighted population rate [95% CI] |
|---|---|---|---|
| 1 answer stated correctly | 99.7 [98.1, 99.9] (299/300) | 99.5 [97.2, 99.9] (199/200) | 99.6 [98.3, 99.9] |
| 2 subject and relation kept | 99.7 [98.1, 99.9] (299/300) | 96.5 [93.0, 98.3] (193/200) | 99.3 [97.9, 99.6] |
| 3 no added fact | 100.0 [98.7, 100.0] (300/300) | 86.0 [80.5, 90.1] (172/200) | 98.5 [97.2, 98.9] |
| 4 grammatical | 98.3 [96.2, 99.3] (295/300) | 98.0 [95.0, 99.2] (196/200) | 98.3 [96.3, 99.2] |
| 5 visually answerable | 94.7 [91.5, 96.7] (284/300) | 96.5 [93.0, 98.3] (193/200) | 94.9 [92.0, 96.7] |
| correct (1 and 2 and 3) | 99.7 [98.1, 99.9] (299/300) | 85.5 [80.0, 89.7] (171/200) | 98.1 [96.7, 98.7] |

**Estimated caption error rate of the training data** (1 − correct, weights 247474/277318 and 29844/277318): **1.9%** [1.3, 3.3].

No counts by position in the (random) item order:

| Items | n | 1 answer stated correctly | 2 subject and relation kept | 3 no added fact | 4 grammatical | 5 visually answerable | correct (1 and 2 and 3) |
|---|--:|--:|--:|--:|--:|--:|--:|
| 1-100 | 100 | 0 | 0 | 5 | 3 | 14 | 5 |
| 101-200 | 100 | 0 | 1 | 5 | 1 | 3 | 5 |
| 201-300 | 100 | 0 | 0 | 4 | 3 | 0 | 4 |
| 301-400 | 100 | 1 | 4 | 7 | 2 | 3 | 8 |
| 401-500 | 100 | 1 | 3 | 7 | 0 | 3 | 8 |

| Criterion | Overlap items | Yes/Yes | Yes/No | No/Yes | No/No | Agreement | Cohen's kappa | Disagreements |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| 1 answer stated correctly | 100 | 99 | 1 | 0 | 0 | 99.0% | 0.00 | 78 |
| 2 subject and relation kept | 100 | 99 | 1 | 0 | 0 | 99.0% | 0.00 | 22 |
| 3 no added fact | 100 | 95 | 1 | 3 | 1 | 96.0% | 0.32 | 37, 38, 56, 78 |
| 4 grammatical | 100 | 97 | 0 | 3 | 0 | 97.0% | 0.00 | 7, 36, 53 |
| 5 visually answerable | 100 | 81 | 5 | 7 | 7 | 88.0% | 0.47 | 34, 43, 54, 56, 69, 73, 74, 77, 82, 85, 87, 96 |
| correct (1 and 2 and 3) | 100 | 94 | 2 | 2 | 2 | 96.0% | 0.48 | 22, 37, 38, 56 |
