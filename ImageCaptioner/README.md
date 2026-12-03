# ImageCaptioner

Question-dependent captioner: BLIP-Large (`Salesforce/blip-image-captioning-large`) with a frozen ViT-L/16 encoder; the text
decoder is fine-tuned with the question as prompt, `question: {q} caption:`. The loss covers the caption tokens only.

**Cross-fitting.** The train2014 images are split into two folds. Each captioner is trained and selected on its own fold and
writes the captions of the other fold, so no caption used to train the VQA model comes from a captioner trained on that image.

| File | Content |
|---|---|
| `train_blip.py` | dataset, model (`BlipQD`), training (DDP), beam search |
| `configs/blip_large_fold.yaml` | all settings (4 epochs, batch 48 per GPU, lr 3e-5, label smoothing 0.1, beam 3) |
| `scripts/kaggle_train_fold.sh` | fold training on Kaggle: `FOLD=0` or `FOLD=1` (about 4.7 h on 2 × T4) |
| `scripts/make_fold_qd.py` | caption records and config of one fold |
| `scripts/eval_fold_captioner.py` | scores a captioner on 10,000 records of the other fold |
| `scripts/blip_caption_vqa.py` | writes captions for a list of questions |
| `scripts/kaggle_find_qd.py` | finds the caption dataset among the Kaggle inputs (checks the number of `ok` records) |
| `butd.py`, `models/third_party/butd/` | bottom-up Faster R-CNN region features |
| `qd_data.py`, `metrics.py`, `packed_cache.py` | data helpers; BLEU, CIDEr, METEOR, ROUGE-L, AnswerHit, yes/no polarity; feature cache |

```
pip install -r requirements.txt
FOLD=0 bash scripts/kaggle_train_fold.sh
```

Parameters: 446.29 M unique, of which 142.60 M (text decoder) are trained. The checkpoint is the epoch with the most correct
captions on the fold's own selection records (AnswerHit on open questions, polarity on yes/no questions); epoch 4 for both folds.

`models/third_party/butd` is the LXMERT/Hugging Face port of the bottom-up detector (see the headers of the files).
