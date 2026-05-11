# VisTex-OVLM: Visual Textualization for Image Prompted Object Detection

[![Paper](https://img.shields.io/badge/Paper-ICCV%202025-blue)](https://arxiv.org/abs/2506.23785)

> Note: this repository has been refreshed to match the newer 2026 GLIP-based codebase we currently use in practice. The legacy snapshot is still recoverable from the git tag `legacy-pre-refresh-20260511`.

## Overview
This repository contains the implementation of our ICCV 2025 paper **"Visual Textualization for Image Prompted Object Detection"**. We propose VisTex-OVLM, a novel image prompted object detection method that introduces visual textualization -- a process that projects a few visual exemplars into the text feature space to enhance Object-level Vision-Language Models' (OVLMs) capability in detecting rare categories that are difficult to describe textually and nearly absent from their pre-training data, while preserving their pre-trained object-text alignment. Specifically, VisTex-OVLM leverages multi-scale textualizing blocks and a multi-stage fusion strategy to integrate visual information from visual exemplars, generating textualized visual tokens that effectively guide OVLMs alongside text prompts. Unlike previous methods, our method maintains the original architecture of OVLM, maintaining its generalization capabilities while enhancing performance in few-shot settings. VisTex-OVLM demonstrates superior performance across open-set datasets which have minimal overlap with OVLM's pre-training data and achieves state-of-the-art results on few-shot benchmarks PASCAL VOC and MSCOCO.

![Method Overview](method.png)

Key Features:
- Multi-scale textualizing blocks (MSTBs) for visual-to-text feature projection
- Non-parametric multi-stage fusion strategy
- Maintains original OVLM architecture and object-text alignment
- Refreshed 2026 GLIP-based segmentation branch and image-prompt pipeline

## Installation
The code is built upon the GLIP framework. Installation steps:

```bash
# 1. Clone this repository
git clone https://github.com/wuyongjianCODE/VisTex-OVLM.git
cd VisTex-OVLM

# 2. Create conda environment (Python 3.7 recommended)
conda create -n vistex python=3.7.12
conda activate vistex

# 3. Install dependencies
python setup.py develop
```

This installs the modified `maskrcnn_benchmark` package from this repository.

## Datasets

This refreshed codebase is driven by dataset aliases defined in `maskrcnn_benchmark/config/paths_catalog.py`. Please align your dataset root and aliases there before running experiments.

Example layout:

```bash
DATASET/
|- coco1s/
|  |- annotations/
|  `- train2017/
|- coco2s/
|  |- annotations/
|  |- train2017/
|  `- val2017/
`- coco2s_epi_spindle/
   `- annotations/
```

## Usage Instructions

Below is a current `ours` example based on the refreshed nucleus-domain setting. It uses the newer tiny segmentation-head config and `IMPROMPT.gvl=-1`.

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train_net.py \
    --config-file configs/pretrain/glip_Swin_L5tiny.yaml \
    --dataset_num=2 \
    --restart True \
    --use-tensorboard \
    --override_output_dir OUTPUT_TRAIN_monu2consep \
    MODEL.BACKBONE.FREEZE_CONV_BODY_AT 1 \
    SOLVER.IMS_PER_BATCH 1 \
    SOLVER.USE_AMP True \
    SOLVER.MAX_ITER 4000 \
    SOLVER.FIND_UNUSED_PARAMETERS False \
    SOLVER.BASE_LR 0.00001 \
    SOLVER.CHECKPOINT_PERIOD 1000 \
    SOLVER.TEST_WITH_INFERENCE True \
    TEST.DURING_TRAINING True \
    TEST.IMS_PER_BATCH 1 \
    TEST.EVAL_TASK detection \
    DATASETS.DISABLE_SHUFFLE True \
    DATASETS.TRAIN "('coco1s_grounding_train',)" \
    DATASETS.TEST "('coco2s_epi_spindle_2017_val',)" \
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
    MODEL.WEIGHT OUTPUT_TRAIN_MONUMASKtiny/model_0004000.pth
```

If you want to directly evaluate a source-domain checkpoint with target-domain few-shot imprompts but **without target fine-tuning**, keep the same command style and additionally set:

```bash
SOLVER.CHECKPOINT_PERIOD 0
MODEL.SAVE_CKPT False
DATASETS.FEW_SHOT 5
DATASETS.SHUFFLE_SEED 1
IMPROMPT.use_trainset_support_cache True
IMPROMPT.shot_num 5
IMPROMPT.support_prompt_seed 1
IMPROMPT.support_apply_during_training True
IMPROMPT.support_use_all_instances True
IMPROMPT.support_active_classes_only True
```

### Key Parameters

```bash
IMPROMPT.gvl: Main switch (-1 enables VisTex-OVLM, 0 reverts to GLIP)
DATASETS.FEW_SHOT: Number of target-domain training shots used by the dataloader
IMPROMPT.shot_num: Number of few-shot support images used by the imprompt branch
IMPROMPT.use_trainset_support_cache: Enables fixed support-image caching from the train set
IMPROMPT.support_prompt_seed: Controls which support manifest / support-image seed is used
```

All parameters are defined in `maskrcnn_benchmark/config/defaults.py`. If a parameter is not explained in the paper or this README, please search for its name inside `maskrcnn_benchmark/`. Dataset aliases should be updated in `maskrcnn_benchmark/config/paths_catalog.py` after downloading the data.

## Checkpoint Sample and Other Config Details for Reproducing

![Table 3](Table3.png)

Taking "VisTex-GLIP shot2" in Table 3 as an example, we released the following files in the output folder after training ([https://pan.baidu.com/s/1wPmoNTOWlWAg2IktOwTaMA](https://pan.baidu.com/s/1wPmoNTOWlWAg2IktOwTaMA), pwd=`5lp4`):

1. `model_best.pth`
2. training log - records performance scores; in this run, the highest score reached 52, which is higher than the value shown in the table
3. config file - contains the full parameter set, including defaults
4. `events.out.tfevents` - for inspecting loss curves, training duration, and more

If you run into issues reproducing our results, first check that your config matches ours. If that does not resolve the problem, the issue is likely with your environment setup. We also provide virtual-environment, GPU/driver, and CUDA/CUDNN information. Usually matching the environment is enough, but CUDA/PyTorch mismatches may still lead to inconsistent results.

The other weights will be released soon.

## Contributions and Feedback

We welcome contributions and feedback. If you find an issue or have suggestions for improvement, please report it through GitHub Issues or submit a Pull Request.

## Citation

If you use this code in your research, please cite the paper as follows:

```bibtex
@article{wu2025visual,
  title={Visual Textualization for Image Prompted Object Detection},
  author={Wu, Yongjian and Zhou, Yang and Saiyin, Jiya and Wei, Bingzheng and Xu, Yan},
  journal={arXiv preprint arXiv:2506.23785},
  year={2025}
}
```
