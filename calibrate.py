"""
calibrate.py — ST-EdgeAdaDet
Step 4: Find the optimal tau_high confidence threshold

Usage:
    python calibrate.py --model_path outputs/appliance_detector_int8.tflite \
                        --val_images_dir data/val/images \
                        --val_annotations_dir data/val/annotations \
                        --label_map_path outputs/label_map.json
"""

import argparse
import json
import os
import glob
import xml.etree.ElementTree as ET
import numpy as np
from pathlib import Path


def load_val_samples(images_dir: str, annotations_dir: str, label_map: dict):
    """Return list of (image_path, gt_class_id, gt_box) tuples."""
    # Invert label map: name -> id
    name_to_id = {v: k for k, v in label_map.items()}
    samples = []

    ann_paths = glob.glob(os.path.join(annotations_dir, "*.xml"))
    if not ann_paths:
        raise FileNotFoundError(f"No XML annotations found in {annotations_dir}")

    for ann_path in ann_paths:
        tree = ET.parse(ann_path)
        root = tree.getroot()
        filename = root.findtext("filename")
        img_path = os.path.join(images_dir, filename)
        if not os.path.exists(img_path):
            continue

        for obj in root.findall("object"):
            name = obj.findtext("n") or obj.findtext("name")
            if name not in name_to_id:
                continue
            bnd = obj.find("bndbox")
            box = [
                float(bnd.findtext("xmin")), float(bnd.findtext("ymin")),
                float(bnd.findtext("xmax")), float(bnd.findtext("ymax")),
            ]
            samples.append((img_path, name_to_id[name], box))

    print(f"Loaded {len(samples)} validation objects from {len(ann_paths)} annotations")
    return samples


def run_inference(model_path: str, samples: list, input_size: int = 320):
    """Run TFLite inference on all samples, collect (score, is_correct) pairs."""
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()

    # Output tensor indices (standard SSD TFLite ordering)
    # [boxes, classes, scores, count]
    scores_list, correct_list = [], []

    print(f"Running inference on {len(samples)} samples...")
    for i, (img_path, gt_class_id, _) in enumerate(samples):
        raw = tf.io.read_file(img_path)
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, [input_size, input_size])
        img = tf.cast(img, inp["dtype"])
        img = tf.expand_dims(img, 0)

        interpreter.set_tensor(inp["index"], img.numpy())
        interpreter.invoke()

        # Try to find score tensor by shape/name
        conf_scores = None
        count_val   = 1
        for o in out:
            data = interpreter.get_tensor(o["index"])
            if data.shape == (1,) or (data.ndim == 1 and data.shape[0] == 1):
                count_val = int(data[0])
            elif data.ndim == 2 and data.shape[1] > 4:
                conf_scores = data[0]  # (num_detections,)

        if conf_scores is None or len(conf_scores) == 0:
            continue

        top_score = float(np.max(conf_scores))
        top_class_idx = int(np.argmax(conf_scores))

        scores_list.append(top_score)
        correct_list.append(int(top_class_idx + 1 == gt_class_id))  # label_map is 1-indexed

        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(samples)}")

    return np.array(scores_list, dtype=np.float32), np.array(correct_list, dtype=np.int32)


def find_tau(scores: np.ndarray, correct: np.ndarray, target_precision: float = 0.90):
    """
    Sweep thresholds from high to low.
    Return the lowest tau where precision >= target_precision.
    """
    results = []
    for tau in np.linspace(0.99, 0.10, 450):
        mask = scores >= tau
        n_accepted = mask.sum()
        if n_accepted < 5:
            continue
        precision   = float(correct[mask].mean())
        recall_rate = float(n_accepted / len(scores))
        l3_rate     = 1.0 - recall_rate
        results.append((tau, precision, recall_rate, l3_rate, n_accepted))

    print("\n{'tau':>6}  {'precision':>10}  {'L1 accept':>10}  {'→ L3':>8}  samples")
    print("-" * 55)
    chosen_tau = 0.85  # conservative fallback
    for tau, prec, acc, l3, n in results:
        marker = ""
        if prec >= target_precision and chosen_tau == 0.85:
            chosen_tau = tau
            marker = "  ← chosen"
        if prec >= target_precision - 0.05:  # print nearby rows
            print(f"{tau:6.2f}  {prec:10.2%}  {acc:10.2%}  {l3:8.2%}  {n}{marker}")

    return chosen_tau


def save_config(tau: float, output_path: str):
    config = {"tau_high": round(float(tau), 4)}
    with open(output_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"\nSaved threshold config → {output_path}")
    print(f"Use TAU_HIGH = {tau:.2f} in ApplianceDetector.kt")


def main():
    parser = argparse.ArgumentParser(description="Calibrate tau_high threshold")
    parser.add_argument("--model_path",          required=True)
    parser.add_argument("--val_images_dir",      required=True)
    parser.add_argument("--val_annotations_dir", required=True)
    parser.add_argument("--label_map_path",      required=True)
    parser.add_argument("--target_precision",    type=float, default=0.90)
    parser.add_argument("--output_config",       default="outputs/threshold_config.json")
    args = parser.parse_args()

    with open(args.label_map_path) as f:
        raw = json.load(f)
        label_map = {int(k): v for k, v in raw.items()}

    samples = load_val_samples(
        args.val_images_dir, args.val_annotations_dir, label_map
    )
    scores, correct = run_inference(args.model_path, samples)

    print(f"\nTotal samples: {len(scores)}")
    print(f"Baseline accuracy (any threshold): {correct.mean():.2%}")

    tau = find_tau(scores, correct, target_precision=args.target_precision)
    save_config(tau, args.output_config)

    print(f"\nDone. Copy this into ApplianceDetector.kt:")
    print(f"  private val TAU_HIGH = {tau:.2f}f")


if __name__ == "__main__":
    main()
