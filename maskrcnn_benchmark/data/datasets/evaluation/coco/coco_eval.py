import json
import logging
import os
import subprocess
import sys
from collections import OrderedDict

import numpy as np
import torch
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_util

from maskrcnn_benchmark.modeling.roi_heads.mask_head.inference import Masker
from maskrcnn_benchmark.structures.bounding_box import BoxList


HOVERNET_FAIR_METRICS_PY = "/home/data/jy/hover_net-master/domain_shift/scripts/eval_metrics.py"


def _jsonify(obj):
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, dict):
        return {str(_jsonify(k)): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, tuple):
        return [_jsonify(v) for v in obj]
    return obj


def _run_hovernet_fair_metrics(coco_gt, coco_results, json_result_file):
    if not os.path.exists(HOVERNET_FAIR_METRICS_PY):
        return None

    out_dir = os.path.dirname(json_result_file)
    base_name = os.path.splitext(os.path.basename(json_result_file))[0]
    gt_path = os.path.join(out_dir, base_name + "_fair_gt.json")
    pred_path = os.path.join(out_dir, base_name + "_fair_pred.json")
    metrics_path = os.path.join(out_dir, base_name + "_fair_metrics.json")

    with open(gt_path, "w") as f:
        json.dump(_jsonify(coco_gt.dataset), f)
    with open(pred_path, "w") as f:
        json.dump(coco_results, f)

    cmd = [
        sys.executable,
        HOVERNET_FAIR_METRICS_PY,
        "--gt", gt_path,
        "--pred", pred_path,
        "--out", metrics_path,
        "--exclude_prefix", "EPI",
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
    except Exception:
        return None
    return metrics_path


class COCOResults(object):
    METRICS = {
        "bbox": ["AP", "AP50", "AP75", "APs", "APm", "APl"],
        "segm": ["AP", "AP50", "AP75", "APs", "APm", "APl"],
    }

    def __init__(self, *iou_types):
        self.results = OrderedDict(
            (iou_type, OrderedDict((metric, -1) for metric in self.METRICS[iou_type]))
            for iou_type in iou_types
            if iou_type in self.METRICS
        )

    def update(self, coco_eval):
        if coco_eval is None:
            return
        stats = coco_eval.stats
        iou_type = coco_eval.params.iouType
        for idx, metric in enumerate(self.METRICS.get(iou_type, [])):
            self.results[iou_type][metric] = stats[idx]

    def __repr__(self):
        return repr(self.results)


def check_expected_results(results, expected_results, sigma_tol):
    return


def _xyxy_to_xywh(box):
    xmin, ymin, xmax, ymax = box.tolist()
    return [xmin, ymin, xmax - xmin, ymax - ymin]


def prepare_for_coco_detection(predictions, dataset, cfg=None):
    coco_results = []
    for image_id, prediction in enumerate(predictions):
        if len(prediction) == 0:
            continue
        original_id = dataset.id_to_img_map[image_id]
        img_info = dataset.get_img_info(image_id)
        prediction = prediction.resize((img_info["width"], img_info["height"]))
        boxes = prediction.bbox
        scores = prediction.get_field("scores").tolist()
        labels = prediction.get_field("labels").tolist()
        mapped_labels = [dataset.contiguous_category_id_to_json_id[i] for i in labels]
        coco_results.extend(
            [
                {
                    "image_id": original_id,
                    "category_id": mapped_labels[k],
                    "bbox": _xyxy_to_xywh(boxes[k]),
                    "score": scores[k],
                }
                for k in range(len(boxes))
            ]
        )
    return coco_results


def prepare_for_coco_segmentation(predictions, dataset):
    masker = Masker(threshold=0.5, padding=1)
    coco_results = []
    for image_id, prediction in enumerate(predictions):
        if len(prediction) == 0:
            continue
        original_id = dataset.id_to_img_map[image_id]
        img_info = dataset.get_img_info(image_id)
        prediction = prediction.resize((img_info["width"], img_info["height"]))
        masks = prediction.get_field("mask")
        if list(masks.shape[-2:]) != [img_info["height"], img_info["width"]]:
            masks = masker([masks], [prediction])[0]
        scores = prediction.get_field("scores").tolist()
        labels = prediction.get_field("labels").tolist()
        mapped_labels = [dataset.contiguous_category_id_to_json_id[i] for i in labels]
        rles = [
            mask_util.encode(np.array(mask[0, :, :, np.newaxis], order="F", dtype=np.uint8))[0]
            for mask in masks
        ]
        for rle in rles:
            rle["counts"] = rle["counts"].decode("utf-8")
        coco_results.extend(
            [
                {
                    "image_id": original_id,
                    "category_id": mapped_labels[k],
                    "segmentation": rles[k],
                    "score": scores[k],
                }
                for k in range(len(rles))
            ]
        )
    return coco_results


def evaluate_predictions_on_coco(coco_gt, coco_results, json_result_file, iou_type):
    with open(json_result_file, "w") as f:
        json.dump(coco_results, f)
    if len(coco_results) == 0:
        return None
    coco_dt = coco_gt.loadRes(json_result_file)
    coco_eval = COCOeval(coco_gt, coco_dt, iou_type)
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    return coco_eval


def do_coco_evaluation(
    dataset,
    predictions,
    box_only,
    output_folder,
    iou_types,
    expected_results,
    expected_results_sigma_tol,
    cfg,
):
    logger = logging.getLogger("maskrcnn_benchmark.inference")
    if output_folder is None:
        dataset_name = getattr(dataset, "name", None)
        if dataset_name is None:
            dataset_name = getattr(dataset, "__class__", type("obj", (), {})).__name__
        cfg_output = getattr(cfg, "OUTPUT_DIR", None) if cfg is not None else None
        base_dir = cfg_output or os.getcwd()
        output_folder = os.path.join(base_dir, "inference", str(dataset_name))
    os.makedirs(output_folder, exist_ok=True)

    coco_results = {}
    if "bbox" in iou_types:
        coco_results["bbox"] = prepare_for_coco_detection(predictions, dataset, cfg=cfg)
    if "segm" in iou_types and cfg.MODEL.MASK_ON:
        coco_results["segm"] = prepare_for_coco_segmentation(predictions, dataset)

    results = COCOResults(*iou_types)
    if getattr(dataset, "coco", None) is not None:
        for iou_type in iou_types:
            if iou_type not in coco_results:
                continue
            file_path = os.path.join(output_folder, iou_type + ".json")
            coco_eval = evaluate_predictions_on_coco(dataset.coco, coco_results[iou_type], file_path, iou_type)
            results.update(coco_eval)
            if iou_type == "segm":
                _run_hovernet_fair_metrics(dataset.coco, coco_results[iou_type], file_path)
    else:
        for iou_type in iou_types:
            if iou_type not in coco_results:
                continue
            file_path = os.path.join(output_folder, iou_type + ".json")
            with open(file_path, "w") as f:
                json.dump(coco_results[iou_type], f)

    logger.info(results)
    check_expected_results(results, expected_results, expected_results_sigma_tol)
    if output_folder:
        torch.save(results, os.path.join(output_folder, "coco_results.pth"))
    return results, coco_results
