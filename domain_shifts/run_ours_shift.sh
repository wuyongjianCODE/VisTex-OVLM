#!/usr/bin/env bash
set -eo pipefail

SHIFT="${1:?shift required}"
GPU="${2:?gpu required}"

export PS1="${PS1-}"
source /opt/anaconda3/etc/profile.d/conda.sh
conda activate tfw

ROOT="/home/data/jy/GLIP"
cd "$ROOT"

wait_for_gpu() {
  local gpu_id="$1"
  local threshold_mb="${2:-2048}"
  while true; do
    local used
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu_id" | head -n 1 | tr -d ' ')
    if [ -n "$used" ] && [ "$used" -le "$threshold_mb" ]; then
      break
    fi
    echo "[WAIT] gpu=${gpu_id} used=${used}MB threshold=${threshold_mb}MB"
    sleep 120
  done
}

case "$SHIFT" in
  monu2consep)
    TRAIN_DATASET="coco2s_epi_spindle_grounding_train"
    TEST_DATASET="coco2s_epi_spindle_2017_val"
    GT_JSON="/home/data/jy/GLIP/DATASET/coco2s_epi_spindle/annotations/instances_val2017.json"
    VIS_ROOT="/home/data/jy/GLIP/OUTPUTcoco2s_epi_spindle_2017_val"
    MODEL_WEIGHT="/home/data/jy/GLIP/OUTPUT_TRAIN_monu2consep/model_final.pth"
    SCREEN_NAME="ourseval"
    ;;
  consep2monu)
    TRAIN_DATASET="coco1s_grounding_train"
    TEST_DATASET="coco1s_2017_val"
    GT_JSON="/home/data/jy/GLIP/DATASET/coco1s/annotations/instances_train2017.json"
    VIS_ROOT="/home/data/jy/GLIP/OUTPUTcoco1s_2017_val"
    MODEL_WEIGHT="/home/data/jy/GLIP/OUTPUT_TRAIN_consep2monu/model_final.pth"
    SCREEN_NAME="ours2eval"
    ;;
  consep2liz)
    TRAIN_DATASET="cocoliz_grounding_train"
    TEST_DATASET="cocoliz_2025_val"
    GT_JSON="/home/data/jy/GLIP/DATASET/Lizard_COCO_256_segm/val.json"
    VIS_ROOT="/home/data/jy/GLIP/OUTPUTcocoliz_2025_val"
    MODEL_WEIGHT="/home/data/jy/GLIP/OUTPUT_TRAIN_consep2liz/model_final.pth"
    SCREEN_NAME="ours3eval"
    ;;
  monu2liz)
    TRAIN_DATASET="cocoliz_grounding_train"
    TEST_DATASET="cocoliz_2025_val"
    GT_JSON="/home/data/jy/GLIP/DATASET/Lizard_COCO_256_segm/val.json"
    VIS_ROOT="/home/data/jy/GLIP/OUTPUTcocoliz_2025_val"
    MODEL_WEIGHT="/home/data/jy/GLIP/OUTPUT_TRAIN_monu2liz/model_final.pth"
    SCREEN_NAME="ours4eval"
    ;;
  pannuke2monu)
    TRAIN_DATASET="coco1s_grounding_train"
    TEST_DATASET="coco1s_2017_val"
    GT_JSON="/home/data/jy/GLIP/DATASET/coco1s/annotations/instances_train2017.json"
    VIS_ROOT="/home/data/jy/GLIP/OUTPUTcoco1s_2017_val"
    MODEL_WEIGHT="/home/data/jy/GLIP/OUTPUT_TRAIN_p/model_final.pth"
    SCREEN_NAME="ours5eval"
    ;;
  consep2pan)
    TRAIN_DATASET="pannuke_grounding_train"
    TEST_DATASET="pannuke_2017_val"
    GT_JSON="/home/data/jy/GLIP/DATASET/pannuke/annotations/instances_val2017.json"
    VIS_ROOT="/home/data/jy/GLIP/OUTPUTpannuke_2017_val"
    MODEL_WEIGHT="/home/data/jy/GLIP/OUTPUT_TRAIN_consep2pan/model_final.pth"
    SCREEN_NAME="ours6eval"
    ;;
  monu2ccrcc)
    TRAIN_DATASET="coco3s_grounding_train"
    TEST_DATASET="coco3s_2017_val"
    GT_JSON="/home/data/jy/GLIP/DATASET/coco3s/annotations/instances_val2017.json"
    VIS_ROOT="/home/data/jy/GLIP/OUTPUTcoco3s_2017_val"
    MODEL_WEIGHT="/home/data/jy/GLIP/OUTPUT_TRAIN_monu2ccrcc/model_final.pth"
    SCREEN_NAME="ours7eval"
    ;;
  consep2ccrcc)
    TRAIN_DATASET="coco3s_grounding_train"
    TEST_DATASET="coco3s_2017_val"
    GT_JSON="/home/data/jy/GLIP/DATASET/coco3s/annotations/instances_val2017.json"
    VIS_ROOT="/home/data/jy/GLIP/OUTPUTcoco3s_2017_val"
    MODEL_WEIGHT="/home/data/jy/GLIP/OUTPUT_TRAIN_consep2ccrcc/model_final.pth"
    SCREEN_NAME="ours8eval"
    ;;
  *)
    echo "Unknown shift: $SHIFT" >&2
    exit 1
    ;;
esac

if [ ! -f "$MODEL_WEIGHT" ]; then
  echo "[ERROR] missing model weight: $MODEL_WEIGHT" >&2
  exit 2
fi

mkdir -p "$ROOT/domain_shifts/logs"
echo "[INFO] shift=$SHIFT gpu=$GPU screen=$SCREEN_NAME weight=$MODEL_WEIGHT"

for SHOT in 1 5 10 50; do
  case "$SHOT" in
    1) MAX_ITER=1000 ;;
    5) MAX_ITER=2000 ;;
    10) MAX_ITER=3000 ;;
    50) MAX_ITER=5000 ;;
    *) MAX_ITER=1000 ;;
  esac
  for SEED in 1 2 3; do
    RUN_DIR="$ROOT/domain_shifts/${SHIFT}EVAL_${SHOT}shot/seed${SEED}"
    RUN_LOG="$RUN_DIR/run.log"
    mkdir -p "$RUN_DIR"

    cp -f "$ROOT/domain_shifts/support_manifests/${TRAIN_DATASET}/${SHOT}shot_seed${SEED}.json" \
      "$RUN_DIR/support_manifest.json"

    if [ -f "$RUN_DIR/gold_metrics_m2.csv" ]; then
      echo "[SKIP] existing metrics for $RUN_DIR"
      continue
    fi

    wait_for_gpu "$GPU" 2048

    LOCK_KEY="${SHIFT}"
    exec 9>"/tmp/ours_${LOCK_KEY}.lock"
    flock 9

    echo "[RUN] shift=$SHIFT shot=$SHOT seed=$SEED max_iter=$MAX_ITER gpu=$GPU" | tee -a "$RUN_LOG"
    TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES="$GPU" python tools/train_net.py \
      --config-file configs/pretrain/glip_Swin_L5tiny.yaml \
      --dataset_num=2 \
      --restart True \
      --use-tensorboard \
      --override_output_dir "$RUN_DIR" \
      MODEL.BACKBONE.FREEZE_CONV_BODY_AT 1 \
      SOLVER.IMS_PER_BATCH 1 \
      SOLVER.USE_AMP True \
      SOLVER.MAX_ITER "$MAX_ITER" \
      SOLVER.FIND_UNUSED_PARAMETERS False \
      SOLVER.BASE_LR 0.00001 \
      SOLVER.CHECKPOINT_PERIOD "$MAX_ITER" \
      SOLVER.TEST_WITH_INFERENCE True \
      TEST.DURING_TRAINING True \
      TEST.IMS_PER_BATCH 1 \
      TEST.EVAL_TASK detection \
      DATASETS.DISABLE_SHUFFLE True \
      DATASETS.TEST "('$TEST_DATASET',)" \
      DATASETS.TRAIN "('$TRAIN_DATASET',)" \
      DATASETS.SHUFFLE_SEED "$SEED" \
      INPUT.MAX_SIZE_TRAIN 800 \
      INPUT.MAX_SIZE_TEST 800 \
      INPUT.FIX_RES True \
      AUGMENT.MULT_MIN_SIZE_TRAIN "(800,)" \
      MODEL.DYHEAD.SCORE_AGG "MEAN" \
      MODEL.MASK_ON True \
      MODEL.BOX_ON False \
      MODEL.RPN_NEED_RETURN_PROPOSALS True \
      GT_MASK_ON False \
      NEED_LABELBOX False \
      froze_fuse 1 \
      FROZEE_SWINT True \
      FROZEE_BERT True \
      eval_segm 1 \
      VISUALIZE True \
      IMPROMPT.gvl -1 \
      IMPROMPT.input_way "input_image_itself" \
      IMPROMPT.embed_768_to_lang 2 \
      IMPROMPT.embed_768_to_lang_adaptively True \
      IMPROMPT.train_gt_1_per_class 1 \
      IMPROMPT.map_module conv \
      IMPROMPT.save_oneshot_imprompts True \
      IMPROMPT.use_trainset_support_cache True \
      IMPROMPT.shot_num "$SHOT" \
      IMPROMPT.support_prompt_seed "$SEED" \
      IMPROMPT.support_branch_bbox_weight 1.0 \
      IMPROMPT.support_branch_mask_weight 0.05 \
      IMPROMPT.support_branch_contour_weight 0.05 \
      IMPROMPT.support_branch_centroid_weight 0.05 \
      IMPROMPT.support_apply_during_training True \
      IMPROMPT.support_use_all_instances True \
      IMPROMPT.support_active_classes_only True \
      SOLVER.SEED "$SEED" \
      MODEL.WEIGHT "$MODEL_WEIGHT" 2>&1 | tee -a "$RUN_LOG"

    LATEST_PRED=$(find "$VIS_ROOT" -maxdepth 2 -type f -name mask.json -printf "%T@ %p\n" | sort -nr | head -n 1 | awk '{print $2}')
    if [ -n "${LATEST_PRED:-}" ] && [ -f "$LATEST_PRED" ]; then
      python "$ROOT/domain_shifts/compute_m2_sidecar.py" \
        --gt-json "$GT_JSON" \
        --pred-json "$LATEST_PRED" \
        --out-dir "$RUN_DIR" \
        --tag "${SHIFT}_shot${SHOT}_seed${SEED}" 2>&1 | tee -a "$RUN_LOG"
      printf '%s\n' "$LATEST_PRED" > "$RUN_DIR/latest_pred_path.txt"
    else
      echo "[WARN] no latest mask.json found under $VIS_ROOT" | tee -a "$RUN_LOG"
    fi

    flock -u 9
    exec 9>&-
  done
done
