# Counts and provenance of the released dataset

File `vqa_v2_question_dependent_captions_train2014.json` (Kaggle `mahdirouzmeh/questiondependentcaptions`, CC BY 4.0),
283,707 records, SHA-256 `0d32a5d789826a81b2e8b1039fa32b588d70c90bd877640b51fba6e1f647995a`. No images are included.

## Counts (logical order)

| Stage | Removed | Records left |
|---|--:|--:|
| VQA v2 train2014 questions | | 443,757 |
| questions about reading text (keywords) | 15,824 | |
| duplicate image–question–answer triples | 88 | 427,845 |
| not directly visual: keyword list | 21,272 | |
| not directly visual: Qwen2.5-3B (knowledge 62,631, opinion 48,468, reading text 11,509) | 122,608 | 283,965 |
| rule failures after regeneration / empty captions | 250 / 8 | **283,707** |

Of the 283,707 records, **67,259** captions were written by templates (what color 37,788; how many 23,903; what is … doing
4,940; who 628) and **216,448** by Qwen2.5-3B. These two numbers are counted on the records that remain after the
classification and the rule checks, not on the 283,965 questions before the rule checks.

| Validation by Qwen2.5-7B | ok | WRONG | GRAMMAR_ISSUE_ONLY |
|---|--:|--:|--:|
| first verdict (283,707 records) | 250,987 | 28,153 | 4,567 |
| 28,153 WRONG regenerated (≤ 2 rounds) | 26,331 | 1,677 | 145 |
| **final** | **277,318** | **1,677** | **4,712** |

**The 277,318 `ok` records are the training data of the captioners** (79,568 images; fold 0: 137,069 training and 1,488
checkpoint-selection records; fold 1: 137,261 and 1,500). The other records are kept for transparency and were not used.
32 questions whose classification reply could not be read were kept as directly visual.

## Actual order of the run

1. keyword filters and duplicates; the first language-model classification got no reply from the model, so every question was
   kept (406,573 after the keyword list);
2. generation with rule checks (Qwen2.5-3B and templates): 406,315 records;
3. language-model classification of the 406,315 generated records (prompt v20): 283,707 kept; it only selects questions and
   changes no caption;
4. validation and regeneration with Qwen2.5-7B.

Classification before generation (the order above and in the paper) is the order of the released code. Running it gives a
dataset of the same construction, not the identical file. The original metadata of the run is in
[`provenance/original_info_train2014.json`](provenance/original_info_train2014.json); the executed code is kept in the
development repository (tag `paper-v8`).
