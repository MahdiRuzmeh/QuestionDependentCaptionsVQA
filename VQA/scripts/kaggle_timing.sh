#!/usr/bin/env bash
# Paper, Table 15: inference time per 1,000 test2015 questions + exact parameter counts. One T4 is used (~35 min).
# Run from the checkout:  cd <repo>/VQA && bash scripts/kaggle_timing.sh
# Inputs: the test2015 images and v2_OpenEnded_mscoco_test2015_questions.json; the outputs of the two BLIP-large fold
#   notebooks (b_blip_fold0_large/best.pt, b_blip_fold1_large/best.pt; or set FOLD0_CKPT= / FOLD1_CKPT=).
# GPU T4 x2, internet on (BUTD and BLIP-Large weights). Output: /kaggle/working/timing/
set -euo pipefail
W=/kaggle/working
OUT=$W/timing
CAP_ROOT=../ImageCaptioner
mkdir -p "$OUT"
export PYTHONIOENCODING=utf-8 HF_HOME=/tmp/hf_cache TOKENIZERS_PARALLELISM=false
find1() { find -L /kaggle/input -name "$1" -type f 2>/dev/null | head -1; }
TEQ=$(find1 v2_OpenEnded_mscoco_test2015_questions.json || true)
TEIMG=$(dirname "$(find1 COCO_test2015_000000000001.jpg || true)")
C0=${FOLD0_CKPT:-$(find -L /kaggle/input -path '*b_blip_fold0_large/best.pt' 2>/dev/null | head -1 || true)}
C1=${FOLD1_CKPT:-$(find -L /kaggle/input -path '*b_blip_fold1_large/best.pt' 2>/dev/null | head -1 || true)}
[ -n "$TEQ" ] || { echo "v2_OpenEnded_mscoco_test2015_questions.json not found"; exit 1; }
[ "$TEIMG" != "." ] || { echo "test2015 images not found"; exit 1; }
if [ ! -f "$C0" ] || [ ! -f "$C1" ]; then
  echo "fold captioners not found; best.pt files under /kaggle/input:"; find -L /kaggle/input -name best.pt 2>/dev/null; exit 1
fi
python -c "import torch; assert torch.cuda.is_available(), 'set Settings -> Accelerator -> GPU T4 x2'; print(torch.cuda.get_device_name(0))"
echo "questions $TEQ | images $TEIMG | fold 0 $C0 | fold 1 $C1"

BUTD_URL=https://s3.amazonaws.com/models.huggingface.co/bert/unc-nlp/frcnn-vg-finetuned
BUTD_SHA=d3bf8ad74828a244a95d85e17a842cc0ac75419a53e4e81ee68386f192bb24c5
WD=$CAP_ROOT/outputs/butd_weights
if [ ! -f "$WD/pytorch_model.bin" ]; then
  mkdir -p "$WD"
  curl -sfL --retry 3 -o "$WD/config.yaml" "$BUTD_URL/config.yaml"
  curl -sfL --retry 3 -o "$WD/pytorch_model.bin" "$BUTD_URL/pytorch_model.bin"
  echo "$BUTD_SHA  $WD/pytorch_model.bin" | sha256sum -c --quiet && echo "BUTD weights OK (sha256)"
fi
CUDA_VISIBLE_DEVICES=0 python scripts/time_inference.py --questions "$TEQ" --images-dir "$TEIMG" --fold0 "$C0" --fold1 "$C1" \
  --device cuda:0 --out "$OUT/timing.json" 2>&1 | tee "$OUT/timing.log"
pip freeze > "$OUT/pip_freeze.txt"
nvidia-smi > "$OUT/nvidia_smi.txt"
ls -la "$OUT"
