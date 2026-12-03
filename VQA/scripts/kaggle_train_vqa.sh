#!/usr/bin/env bash
# Train the VQA model (MCAN + GloVe 840B), seeds in parallel on 2 x T4.
# Run from the checkout:  cd <repo>/VQA && MODE=baseline bash scripts/kaggle_train_vqa.sh
#   MODE=baseline : no captions           MODE=captions : with captions (question-dependent, generic or fixed)
# Env: FINAL=1 (default)  train on all train2014 + val2014 questions, answer test2015 (EvalAI files), configs/mcan_final.yaml
#      FINAL=0            development run, configs/mcan_dev.yaml
#      SEEDS="0 1"        one seed per GPU
#      CAPTIONS_FILE      captions of the training questions (default captions_crossfit_large.json)
#      CAPTIONS_TEST_FILE captions of test2015 (default captions_test2015_large.json)
#      RUN                output folder name
# Inputs: mnhlfuch/vqa-v2, the caption dataset, BUTD caches (train2014, val2014; test2015 for FINAL=1), GloVe 840B 300d,
#   the caption files (MODE=captions). Internet on. Output: /kaggle/working/<RUN>/
set -euo pipefail
MODE=${MODE:-baseline}
SEEDS=${SEEDS:-"0 1"}
CAPTION_DROPOUT=${CAPTION_DROPOUT:-}
CAPTIONS_FILE=${CAPTIONS_FILE:-captions_crossfit_large.json}
# Finglish: FINAL=1 → model-e nahaei: train roye hame train+val (config final_train), javab-e hame soal haye test2015
FINAL=${FINAL:-1}
CONFIG=${CONFIG:-$([ "$FINAL" = 1 ] && echo configs/mcan_final.yaml || echo configs/mcan_dev.yaml)}
CAPTIONS_TEST_FILE=${CAPTIONS_TEST_FILE:-captions_test2015_large.json}
KEEP_SCORES=${KEEP_SCORES:-0}
RUN=${RUN:-vqa_$MODE}
[[ "$MODE" == "baseline" || "$MODE" == "captions" ]] || { echo "MODE must be baseline or captions"; exit 1; }
W=/kaggle/working
WORK=$W/$RUN
CFG=$W/configs/$RUN.yaml
CAP_ROOT=../ImageCaptioner
mkdir -p "$WORK/captions" "$W/configs"
export PYTHONIOENCODING=utf-8
START=$SECONDS

read -r NGPU <<<"$(python -c "import torch; print(torch.cuda.device_count())")"
[ "$NGPU" -ge 2 ] || { echo "Need 2 GPUs (found $NGPU): set Settings → Accelerator → GPU T4 x2"; exit 1; }
find1() { find -L /kaggle/input -name "$1" -type f 2>/dev/null | head -1; }
TRQ=$(find1 v2_OpenEnded_mscoco_train2014_questions.json); TRA=$(find1 v2_mscoco_train2014_annotations.json)
VAQ=$(find1 v2_OpenEnded_mscoco_val2014_questions.json);   VAA=$(find1 v2_mscoco_val2014_annotations.json)
TRIMG=$(dirname "$(find1 COCO_train2014_000000000009.jpg)"); VAIMG=$(dirname "$(find1 COCO_val2014_000000000042.jpg)")
QD=$(cd "$CAP_ROOT" && python scripts/kaggle_find_qd.py configs/blip_large_fold.yaml)
# Finglish: GloVe 840B (vocab-e bozorgtar) age attach shode, vagarna har glove*300d*.txt
GLOVE=$(find -L /kaggle/input -type f -iname 'glove.840B*300d*.txt' 2>/dev/null | head -1 || true)
[ -n "$GLOVE" ] || GLOVE=$(find -L /kaggle/input -type f -iname 'glove*300d*.txt' 2>/dev/null | head -1 || true)
CACHES=()
# Finglish: cache-e test2015 joda (mostaghim khoonde mishe), na baraye copy-e train/val
while IFS= read -r m; do CACHES+=("$(dirname "$m")"); done < <(find -L /kaggle/input -name meta.json -path '*butd_*' 2>/dev/null | grep -v butd_test2015)
TEQ=""; TECACHE=""; TECAP=""
if [ "$FINAL" = "1" ]; then
  TEQ=$(find1 v2_OpenEnded_mscoco_test2015_questions.json)
  TECACHE=$(dirname "$(find -L /kaggle/input -name meta.json -path '*butd_test2015*' 2>/dev/null | head -1)")
  [ -n "$TEQ" ] || { echo "FINAL: v2_OpenEnded_mscoco_test2015_questions.json not found"; exit 1; }
  [ "$TECACHE" != "." ] || { echo "FINAL: test2015 BUTD cache (butd_test2015/meta.json) not found: attach the test2015 cache dataset"; exit 1; }
  if [ "$MODE" = "captions" ]; then
    TECAP=$(find -L /kaggle/input -name "$CAPTIONS_TEST_FILE" -type f -printf '%s %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)
    [ -n "$TECAP" ] || { echo "FINAL: $CAPTIONS_TEST_FILE not found: attach the test2015 captioning output (step 2b)"; exit 1; }
  fi
  echo "FINAL: test2015 questions $TEQ | features $TECACHE | captions ${TECAP:-none (baseline)}"
fi
for v in TRQ TRA VAQ VAA; do [ -n "${!v}" ] || { echo "VQA v2 file missing ($v)"; exit 1; }; done
[ "$TRIMG" != "." ] && [ "$VAIMG" != "." ] || { echo "COCO train2014/val2014 images not found"; exit 1; }
[ -n "$GLOVE" ] || echo "WARNING: no glove*300d*.txt attached -> random word embeddings (weaker model)"
[ ${#CACHES[@]} -ge 2 ] || echo "WARNING: fewer than 2 BUTD caches attached (qd-butd-packed + qd-butd-val2014) -> extra extraction time"
# Finglish: feature ha (~18 GB) → /tmp age ja dare (/kaggle/working faghat 20 GB)
FREE_TMP=$(df -BG --output=avail /tmp | tail -1 | tr -dc '0-9')
FEAT=$([ "$FREE_TMP" -ge 30 ] && echo /tmp/vqa_features || echo "$WORK/features")
echo "captions file: $CAPTIONS_FILE"
echo "RUN $RUN | MODE $MODE | config $CONFIG | caption dropout ${CAPTION_DROPOUT:-config} | seeds $SEEDS"
echo "QD $QD"
echo "GloVe ${GLOVE:-none}"
echo "feature caches: ${CACHES[*]:-none}"
echo "features -> $FEAT (/tmp free $FREE_TMP GB)"

python - "$CFG" "$WORK" "$QD" "$TRQ" "$TRA" "$VAQ" "$VAA" "$TRIMG" "$VAIMG" "$FEAT" "$GLOVE" "$CONFIG" "$CAPTION_DROPOUT" "$FINAL" "$TEQ" "$TECACHE" "$TECAP" <<'EOF'
import sys, yaml
dst, work, qd, trq, tra, vaq, vaa, trimg, vaimg, feat, glove, base, drop, final, teq, tecache, tecap = sys.argv[1:]
cfg = yaml.safe_load(open(base))
cfg.update(work_dir=work, qd_captions_json=qd, train_questions_json=trq, train_annotations_json=tra,
           val_questions_json=vaq, val_annotations_json=vaa, train_images_dir=trimg, val_images_dir=vaimg,
           features_dir=feat, glove_path=glove or None,
           caption_requests_json=f"{work}/caption_requests.json", captions_json=f"{work}/captions/captions_crossfit.json")
if drop:  # Finglish: faghat age env set shode, vagarna meghdar-e config
    cfg["caption_dropout"] = float(drop)
if final == "1":
    assert cfg.get("final_train"), "FINAL=1 needs a config with final_train: true (configs/mcan_final.yaml)"
    cfg.update(test2015_questions_json=teq, test2015_features_dir=tecache)
    if tecap:
        cfg["captions_test2015_json"] = tecap
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
print(f"config {dst}: batch {cfg['batch_size']}, epochs {cfg['epochs']}, caption_dropout {cfg.get('caption_dropout', 0)}, "
      f"final_train {cfg.get('final_train', False)}")
EOF

echo "== 1. split (train2014 + val2014) =="
python make_split.py --config "$CFG"
python - "$WORK" <<'EOF'
import json, sys
req = json.load(open(f"{sys.argv[1]}/caption_requests.json")); small = json.load(open("data/blip_caption_requests.json"))
for s in ("dev", "test"):
    assert [r["question_id"] for r in req if r["vqa_split"] == s] == [r["question_id"] for r in small if r["vqa_split"] == s], s
print(f"dev/test identical to the earlier experiments; {len(req)} questions")
EOF

echo "== 2. BUTD features (copy from caches, extract the rest on 2 GPUs) =="
BUTD_URL=https://s3.amazonaws.com/models.huggingface.co/bert/unc-nlp/frcnn-vg-finetuned
BUTD_SHA=d3bf8ad74828a244a95d85e17a842cc0ac75419a53e4e81ee68386f192bb24c5
WD=$CAP_ROOT/outputs/butd_weights
if [ ! -f "$WD/pytorch_model.bin" ]; then
  mkdir -p "$WD"
  curl -sfL --retry 3 -o "$WD/config.yaml" "$BUTD_URL/config.yaml"
  curl -sfL --retry 3 -o "$WD/pytorch_model.bin" "$BUTD_URL/pytorch_model.bin"
  echo "$BUTD_SHA  $WD/pytorch_model.bin" | sha256sum -c --quiet && echo "BUTD weights OK (sha256)"
fi
PK=()
[ ${#CACHES[@]} -gt 0 ] && PK=(--packed-dir "${CACHES[@]}")
python prepare_regions.py --config "$CFG" --init-only "${PK[@]}" 2>&1 | grep -v "it/s"
for k in 0 1; do
  python prepare_regions.py --config "$CFG" --shard $k/2 --device cuda:$k > "$WORK/regions_gpu$k.log" 2>&1 &
  eval "R$k=\$!"
done
wait $R0; wait $R1
grep -h "shard" "$WORK"/regions_gpu*.log | grep -v "it/s" || true
echo "features ready after $(( (SECONDS - START) / 60 )) min"

CAPS=none
if [ "$MODE" = "captions" ]; then
  CAPS=blip
  echo "== 3. captions =="
  CAPF=$(find -L /kaggle/input -name "$CAPTIONS_FILE" -type f -printf '%s %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)
  [ -n "$CAPF" ] || { echo "$CAPTIONS_FILE not found in the inputs: attach the captioning notebook's output"; exit 1; }
  echo "captions: $CAPF"
  cp "$CAPF" "$WORK/captions/captions_crossfit.json"
  python - "$WORK" <<'EOF'
import json, sys
w = sys.argv[1]; req = json.load(open(f"{w}/caption_requests.json")); cap = json.load(open(f"{w}/captions/captions_crossfit.json"))
miss = sum(str(r["question_id"]) not in cap for r in req)
print(f"captions: {len(cap)} for {len(req)} questions, missing {miss}")
sys.exit(1 if miss else 0)
EOF
  echo "captions ready after $(( (SECONDS - START) / 60 )) min"
fi

echo "== 4. train + test =="
train() { python train_vqa.py --config "$CFG" --captions $CAPS --seed $1 --device cuda:$2 > "$WORK/train_s$1.log" 2>&1; }
read -r -a S <<<"$SEEDS"
train "${S[0]}" 0 & T0=$!
[ ${#S[@]} -ge 2 ] && { train "${S[1]}" 1 & T1=$!; }
wait $T0; [ ${#S[@]} -ge 2 ] && wait $T1
grep -h -E "^\[" "$WORK"/train_s*.log
python summarize_vqa.py --runs "$WORK/runs" --out "$WORK/summary.md"
if [ "$FINAL" = "1" ]; then
  echo "== 5. EvalAI result files (test2015: test-dev + test-standard) =="
  mapfile -t RDIRS < <(find "$WORK/runs" -name test2015_scores.npy -printf '%h\n' | sort)
  for d in "${RDIRS[@]}"; do cp "$d/test2015_results.json" "$WORK/${RUN}_$(basename "$d")_test2015.json"; done
  python scripts/test2015_results.py --runs "${RDIRS[@]}" --questions "$TEQ" --out "$WORK/${RUN}_ensemble_test2015.json"
  # Finglish: score ha (~2.8 GB baraye har seed) faghat baraye ensemble — pak mishan (KEEP_SCORES=1 → nagah dar)
  [ "$KEEP_SCORES" = "1" ] || find "$WORK/runs" -name test2015_scores.npy -delete
  ls -la "$WORK"/*_test2015.json
fi
rm -rf "$FEAT" "$WORK/features"
echo "total $(( (SECONDS - START) / 60 )) min"
echo "VQA_${MODE^^}_DONE ($RUN)"
