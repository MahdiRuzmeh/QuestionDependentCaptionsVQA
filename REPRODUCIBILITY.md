# Reproducing the results

Official VQA v2 test-standard: **73.16** (question-dependent captions, two-seed ensemble) against **69.56** (same model without
captions). All GPU steps ran on Kaggle with 2 × T4, one notebook per step; the inputs are listed at the top of each script.

## 0. Data

| File | Source |
|---|---|
| VQA v2 train2014 / val2014 questions and annotations, test2015 questions | visualqa.org |
| COCO train2014, val2014, test2015 images | cocodataset.org |
| GloVe 840B 300-d | nlp.stanford.edu |
| Bottom-up detector `unc-nlp/frcnn-vg-finetuned` | downloaded by the scripts (SHA-256 checked) |
| BLIP-Large `Salesforce/blip-image-captioning-large` | downloaded from Hugging Face |
| Question-dependent caption dataset | Kaggle `mahdirouzmeh/questiondependentcaptions`, or step 1 |

## 1. Caption dataset

```
cd CaptionGenerator
python generate.py --split train --llm --model qwen2.5:3b-instruct-q4_K_M --validation-llm qwen2.5:7b-instruct-q4_K_M
```

On Kaggle: `kaggle/kaggle_runner.py` (steps 1–2) and `kaggle/kaggle_validation_runner.py` (step 3). See
[`CaptionGenerator/README.md`](CaptionGenerator/README.md).

**How the released file was made.** The released dataset was produced by an earlier version of this code (git tag `paper-v8`,
folder `QuestionDependentCaptionGenerator/`), in this order: keyword filters and keyword list, caption generation with rule
checks (3B), classification of the generated records (3B; the first classification run got no reply from the model, so
classification was run on the 406,315 generated records), validation and regeneration (7B). The earlier version also let the
3B model mark captions during generation; that mark neither removed nor changed any caption, the 7B validation judged all
283,707 records regardless of it, and it is not part of the release. The prompts and rules are unchanged. The original metadata block of the released file, with all
counts of the run, is kept in `CaptionGenerator/provenance/original_info_train2014.json`. Running the present
code gives a dataset of the same construction, not the identical file.

## 2. Captioners (two notebooks, about 4.7 h each)

```
cd ImageCaptioner
FOLD=0 bash scripts/kaggle_train_fold.sh
FOLD=1 bash scripts/kaggle_train_fold.sh
```

Folds: `VQA/data/crossfit_folds.json` (seed 0). Training / selection records: 137,069 / 1,488 (fold 0), 137,261 / 1,500 (fold 1).

## 3. Captions for all questions

```
cd VQA
PART=trainval bash scripts/kaggle_captions.sh    # 658,111 questions, captioner of the other fold
PART=test2015 bash scripts/kaggle_captions.sh    # 447,793 questions, captioner image_id mod 2
```

## 4. Region features

```
bash scripts/kaggle_val2014_cache.sh
bash scripts/kaggle_test2015_cache.sh
```

train2014 features that are not in an attached cache are extracted by the VQA runner.

## 5. VQA models (one notebook per row)

```
cd VQA
MODE=baseline RUN=vqa_final_baseline bash scripts/kaggle_train_vqa.sh
MODE=captions RUN=vqa_final          bash scripts/kaggle_train_vqa.sh
```

Each run trains seeds 0 and 1 on all 658,111 train2014 + val2014 questions for 10 epochs and writes the EvalAI files
(`*_s0_test2015.json`, `*_s1_test2015.json`, `*_ensemble_test2015.json` = mean sigmoid score of the seeds).

## 6. Control captions

```
PART=trainval bash scripts/kaggle_generic_captions.sh ; PART=test2015 bash scripts/kaggle_generic_captions.sh
bash scripts/kaggle_fixed_captions.sh
MODE=captions RUN=vqa_final_generic CAPTIONS_FILE=captions_crossfit_generic.json CAPTIONS_TEST_FILE=captions_test2015_generic.json bash scripts/kaggle_train_vqa.sh
MODE=captions RUN=vqa_final_fixed   CAPTIONS_FILE=captions_crossfit_fixed.json   CAPTIONS_TEST_FILE=captions_test2015_fixed.json   bash scripts/kaggle_train_vqa.sh
```

## 7. Cost

`bash scripts/kaggle_timing.sh`: inference time per 1,000 test2015 questions and parameter counts.

## Versions

PyTorch 2.11.0+cu130 (captioner fine-tuning, from the logs). Other package versions were not recorded at training
time; `VQA/results/timing/pip_freeze.txt` lists the Kaggle image of the timing run (1 December 2026; same PyTorch, transformers 5.20.2).
The release was refactored after the experiments: unused models and ablations were removed. On synthetic data the VQA training
code gives exactly the same losses and scores as the code of the experiments (tag `paper-v8`).
