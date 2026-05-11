import argparse
import csv
import json
import os
import tempfile

from maskrcnn_benchmark.utils.visualize import compute_metrics2


METRIC_ORDER = ["Dice", "HD", "AJI", "Diceobj", "PQ", "F1"]


def normalize_pred_input(pred_json):
    with open(pred_json, "r", encoding="utf-8") as f:
        pred_data = json.load(f)

    pred_input = pred_json
    tmp_path = None
    if isinstance(pred_data, dict) and "annotations" in pred_data:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            json.dump(pred_data["annotations"], tmp)
            tmp_path = tmp.name
            pred_input = tmp_path
    return pred_input, tmp_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-json", required=True)
    parser.add_argument("--pred-json", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    pred_input, tmp_path = normalize_pred_input(args.pred_json)
    try:
        metrics = compute_metrics2(args.gt_json, pred_input)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "gold_metrics_m2.json")
    csv_path = os.path.join(args.out_dir, "gold_metrics_m2.csv")
    pred_ref_path = os.path.join(args.out_dir, "pred_json_path.txt")

    payload = {
        "tag": args.tag,
        "gt_json": args.gt_json,
        "pred_json": args.pred_json,
        "metrics": {k: metrics.get(k) for k in METRIC_ORDER},
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tag", "gt_json", "pred_json"] + METRIC_ORDER)
        writer.writerow([args.tag, args.gt_json, args.pred_json] + [metrics.get(k) for k in METRIC_ORDER])

    with open(pred_ref_path, "w", encoding="utf-8") as f:
        f.write(args.pred_json + "\n")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
