# VQA

MCAN (Yu et al., CVPR 2019; encoder–decoder, 6 layers, 512-d) on 36 bottom-up regions plus their mean. The caption model adds a
caption LSTM, type embeddings and up to 24 caption tokens next to the region tokens in the decoder, with whole-caption dropout
(0.3). Without captions it is the baseline.

| File | Content |
|---|---|
| `models_vqa.py` | the model |
| `train_vqa.py` | training and evaluation (`--captions none` or `blip`) |
| `configs/mcan_final.yaml` | final models: all train2014 + val2014 questions, 10 epochs |
| `configs/mcan_dev.yaml` | development runs (validation and development set held out) |
| `make_split.py`, `make_crossfit_folds.py`, `data/` | splits, caption requests, image folds |
| `prepare_regions.py`, `extract_images_packed.py` | region features |
| `scripts/kaggle_captions.sh` | question-dependent captions for all questions |
| `scripts/kaggle_generic_captions.sh`, `kaggle_fixed_captions.sh` | control captions |
| `scripts/kaggle_train_vqa.sh` | training and EvalAI files |
| `scripts/kaggle_val2014_cache.sh`, `kaggle_test2015_cache.sh` | feature caches |
| `scripts/kaggle_timing.sh`, `time_inference.py` | inference time and parameter counts |
| `results/` | official EvalAI results of the four conditions (two seeds and ensemble); `timing/`: measured times, parameters, packages |

| Model | Parameters |
|---|--:|
| baseline | 56,459,466 |
| fixed caption | 58,127,562 |
| generic captions | 58,219,962 |
| question-dependent captions | 58,769,862 |

Commands: [`REPRODUCIBILITY.md`](../REPRODUCIBILITY.md). In `results/`, the ensemble files of the baseline and of the
question-dependent model contain test-dev and test-standard; all other files contain test-dev.
