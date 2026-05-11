#!/usr/bin/env bash
set -eo pipefail

TASK="${1:?task required}"
CASE_NAME="${2:?case required}"
GPU="${3:?gpu required}"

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

case "$TASK" in
  monu2consep)
    TRAIN_DATASET="coco2s_epi_spindle_grounding_train"
    TEST_DATASET="coco2s_epi_spindle_2017_val"
    GT_JSON="/home/data/jy/GLIP/DATASET/coco2s_epi_spindle/annotations/instances_val2017.json"
    VIS_ROOT="/home/data/jy/GLIP/OUTPUTcoco2s_epi_spindle_2017_val"
    MODEL_WEIGHT="/home/data/jy/GLIP/OUTPUT_TRAIN_monu2consep/model_final.pth"
    ;;
  consep2monu)
    TRAIN_DATASET="coco1s_grounding_train"
    TEST_DATASET="coco1s_2017_val"
    GT_JSON="/home/data/jy/GLIP/DATASET/coco1s/annotations/instances_train2017.json"
    VIS_ROOT="/home/data/jy/GLIP/OUTPUTcoco1s_2017_val"
    MODEL_WEIGHT="/home/data/jy/GLIP/OUTPUT_TRAIN_consep2monu/model_final.pth"
    ;;
  *)
    echo "Unknown task: $TASK" >&2
    exit 2
    ;;
esac

SHOT=5
SEED=1
MAX_ITER=2000
CHECKPOINT_PERIOD=2000
NUM_WORKERS=4
ALT=False
TEXT_OVERRIDE=False
USE_SUPPORT=True
BBOX_W=1.0
MASK_W=0.05
CONTOUR_W=0.05
CENTROID_W=0.05
SHOT_FUSION="concat"
STAGE_FUSION="max"
TAG=""
PY_ENTRY="tools/train_net.py"

if [ "$TASK" = "consep2monu" ]; then
  NUM_WORKERS=0
fi

case "$CASE_NAME" in
  table8_noalt)
    ALT=False
    BBOX_W=0.0
    MASK_W=1.0
    CONTOUR_W=1.0
    CENTROID_W=1.0
    TAG="table8_noalt"
    ;;
  table8_alt)
    ALT=True
    PY_ENTRY="tools/finetune.py"
    BBOX_W=0.0
    MASK_W=1.0
    CONTOUR_W=1.0
    CENTROID_W=1.0
    TAG="table8_alt"
    ;;
  table9_add)
    BBOX_W=0.0
    MASK_W=1.0
    CONTOUR_W=1.0
    CENTROID_W=1.0
    SHOT_FUSION="add"
    TAG="table9_add"
    ;;
  table9_max)
    BBOX_W=0.0
    MASK_W=1.0
    CONTOUR_W=1.0
    CENTROID_W=1.0
    SHOT_FUSION="max"
    TAG="table9_max"
    ;;
  table9_average)
    BBOX_W=0.0
    MASK_W=1.0
    CONTOUR_W=1.0
    CENTROID_W=1.0
    SHOT_FUSION="average"
    TAG="table9_average"
    ;;
  table9_concat)
    BBOX_W=0.0
    MASK_W=1.0
    CONTOUR_W=1.0
    CENTROID_W=1.0
    SHOT_FUSION="concat"
    TAG="table9_concat"
    ;;
  table7_global)
    BBOX_W=1.0
    MASK_W=0.0
    CONTOUR_W=0.0
    CENTROID_W=0.0
    TAG="table7_global"
    ;;
  table7_text_f)
    BBOX_W=0.0
    MASK_W=1.0
    CONTOUR_W=0.0
    CENTROID_W=0.0
    TAG="table7_text_f"
    ;;
  table7_text_e)
    BBOX_W=0.0
    MASK_W=0.0
    CONTOUR_W=1.0
    CENTROID_W=0.0
    TAG="table7_text_e"
    ;;
  table7_text_o)
    BBOX_W=0.0
    MASK_W=0.0
    CONTOUR_W=0.0
    CENTROID_W=1.0
    TAG="table7_text_o"
    ;;
  table7_text_fe)
    BBOX_W=0.0
    MASK_W=1.0
    CONTOUR_W=1.0
    CENTROID_W=0.0
    TAG="table7_text_fe"
    ;;
  table7_text_fo)
    BBOX_W=0.0
    MASK_W=1.0
    CONTOUR_W=0.0
    CENTROID_W=1.0
    TAG="table7_text_fo"
    ;;
  table7_text_eo)
    BBOX_W=0.0
    MASK_W=0.0
    CONTOUR_W=1.0
    CENTROID_W=1.0
    TAG="table7_text_eo"
    ;;
  table7_notext_feo)
    BBOX_W=0.0
    MASK_W=1.0
    CONTOUR_W=1.0
    CENTROID_W=1.0
    TEXT_OVERRIDE=True
    TAG="table7_notext_feo"
    ;;
  table7_text_feo)
    BBOX_W=0.0
    MASK_W=1.0
    CONTOUR_W=1.0
    CENTROID_W=1.0
    TAG="table7_text_feo"
    ;;
  table7_dstseen_zero)
    USE_SUPPORT=False
    BBOX_W=0.0
    MASK_W=0.0
    CONTOUR_W=0.0
    CENTROID_W=0.0
    TAG="table7_dstseen_zero"
    ;;
  *)
    echo "Unknown case: $CASE_NAME" >&2
    exit 3
    ;;
esac

if [ ! -f "$MODEL_WEIGHT" ]; then
  echo "[ERROR] missing model weight: $MODEL_WEIGHT" >&2
  exit 4
fi

RUN_DIR="$ROOT/ablation_tables/${TAG}/${TASK}"
mkdir -p "$RUN_DIR"
RUN_LOG="$RUN_DIR/run.log"

cp -f "$ROOT/domain_shifts/support_manifests/${TRAIN_DATASET}/${SHOT}shot_seed${SEED}.json" \
  "$RUN_DIR/support_manifest.json"

if [ -f "$RUN_DIR/gold_metrics_m2.csv" ]; then
  echo "[SKIP] existing metrics for $RUN_DIR"
  exit 0
fi

wait_for_gpu "$GPU" 2048

echo "[RUN] task=$TASK case=$CASE_NAME gpu=$GPU tag=$TAG" | tee -a "$RUN_LOG"
COMMON_ARGS=(
  --config-file configs/pretrain/glip_Swin_L5tiny.yaml
  --restart True
  --override_output_dir "$RUN_DIR"
)

if [ "$PY_ENTRY" = "tools/train_net.py" ]; then
  COMMON_ARGS+=(--dataset_num=2 --use-tensorboard)
fi

TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES="$GPU" python "$PY_ENTRY" \
  "${COMMON_ARGS[@]}" \
  MODEL.BACKBONE.FREEZE_CONV_BODY_AT 1 \
  SOLVER.IMS_PER_BATCH 1 \
  SOLVER.USE_AMP True \
  SOLVER.MAX_ITER "$MAX_ITER" \
  SOLVER.FIND_UNUSED_PARAMETERS False \
  SOLVER.BASE_LR 0.00001 \
  SOLVER.CHECKPOINT_PERIOD "$CHECKPOINT_PERIOD" \
  SOLVER.TEST_WITH_INFERENCE True \
  TEST.DURING_TRAINING True \
  TEST.IMS_PER_BATCH 1 \
  TEST.EVAL_TASK detection \
  DATASETS.DISABLE_SHUFFLE True \
  DATASETS.ALTERNATIVE_TRAINING "$ALT" \
  DATASETS.TEST "('$TEST_DATASET',)" \
  DATASETS.TRAIN "('$TRAIN_DATASET',)" \
  DATASETS.SHUFFLE_SEED "$SEED" \
  DATALOADER.NUM_WORKERS "$NUM_WORKERS" \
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
  IMPROMPT.use_trainset_support_cache "$USE_SUPPORT" \
  IMPROMPT.shot_num "$SHOT" \
  IMPROMPT.support_prompt_seed "$SEED" \
  IMPROMPT.support_branch_bbox_weight "$BBOX_W" \
  IMPROMPT.support_branch_mask_weight "$MASK_W" \
  IMPROMPT.support_branch_contour_weight "$CONTOUR_W" \
  IMPROMPT.support_branch_centroid_weight "$CENTROID_W" \
  IMPROMPT.support_apply_during_training True \
  IMPROMPT.support_use_all_instances True \
  IMPROMPT.support_active_classes_only True \
  IMPROMPT.shot_fusion "$SHOT_FUSION" \
  IMPROMPT.stage_fusion "$STAGE_FUSION" \
  IMPROMPT.override_text_prompt "$TEXT_OVERRIDE" \
  SOLVER.SEED "$SEED" \
  MODEL.WEIGHT "$MODEL_WEIGHT" 2>&1 | tee -a "$RUN_LOG"

LATEST_PRED=$(find "$VIS_ROOT" -maxdepth 2 -type f -name mask.json -printf "%T@ %p\n" | sort -nr | head -n 1 | awk '{print $2}')
if [ -n "${LATEST_PRED:-}" ] && [ -f "$LATEST_PRED" ]; then
  python "$ROOT/domain_shifts/compute_m2_sidecar.py" \
    --gt-json "$GT_JSON" \
    --pred-json "$LATEST_PRED" \
    --out-dir "$RUN_DIR" \
    --tag "${TAG}_${TASK}" 2>&1 | tee -a "$RUN_LOG"
  printf '%s\n' "$LATEST_PRED" > "$RUN_DIR/latest_pred_path.txt"
else
  echo "[WARN] no latest mask.json found under $VIS_ROOT" | tee -a "$RUN_LOG"
fi
