"""
train.py — ST-EdgeAdaDet
Step 1: Prepare dataset
Step 2: Fine-tune SSDLite + MobileNetV3-Large

Usage:
    python train.py --images_dir data/images \
                    --annotations_dir data/annotations \
                    --val_images_dir data/val/images \
                    --val_annotations_dir data/val/annotations \
                    --output_dir outputs/
"""

import argparse
import os
import json
from pathlib import Path

# ── Imports ───────────────────────────────────────────────────────────────────
try:
    import tensorflow as tf
    from tflite_model_maker import object_detector
    from tflite_model_maker.object_detector import DataLoader
except ImportError:
    raise SystemExit(
        "Missing packages. Run:\n"
        "  pip install tflite-model-maker tensorflow\n"
        "On Apple Silicon:\n"
        "  pip install tensorflow-macos tensorflow-metal tflite-model-maker"
    )


# ── Default appliance label map ───────────────────────────────────────────────
DEFAULT_LABEL_MAP = {
    1: "refrigerator",
    2: "washing_machine",
    3: "television",
    4: "microwave",
    5: "dishwasher",
    6: "air_conditioner",
    7: "oven",
    8: "dryer",
}


def load_data(images_dir: str, annotations_dir: str, label_map: dict) -> DataLoader:
    """Load Pascal VOC formatted dataset."""
    print(f"Loading data from {images_dir} ...")
    data = DataLoader.from_pascal_voc(
        images_dir=images_dir,
        annotations_dir=annotations_dir,
        label_map=label_map,
    )
    print(f"  Loaded {len(data)} samples, classes: {list(label_map.values())}")
    return data


def train(
    train_data: DataLoader,
    val_data: DataLoader,
    output_dir: str,
    epochs: int = 50,
    batch_size: int = 16,
    learning_rate: float = 0.08,
    unfreeze_backbone: bool = False,
):
    """Fine-tune SSDLite + MobileNetV3-Large."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("\nBuilding model spec (SSDLite + MobileNetV3-Large)...")
    spec = object_detector.EfficientDetLite0Spec(
        hparams={
            "learning_rate": learning_rate,
            "lr_warmup_init": 0.005,
            "lr_warmup_epoch": 1.0,
        }
    )

    print(f"Training for {epochs} epochs (backbone frozen = {not unfreeze_backbone})...")
    model = object_detector.create(
        train_data=train_data,
        model_spec=spec,
        validation_data=val_data,
        epochs=epochs,
        batch_size=batch_size,
        train_whole_model=unfreeze_backbone,
    )

    print("\nEvaluating on validation set...")
    eval_results = model.evaluate(val_data)
    print(f"  mAP: {eval_results.get('AP', 0):.4f}")
    print(f"  AP50: {eval_results.get('AP50', 0):.4f}")

    # Save SavedModel for further use
    saved_model_dir = os.path.join(output_dir, "saved_model")
    model.export(export_dir=saved_model_dir, export_format=["saved_model"])
    print(f"\nSaved model → {saved_model_dir}")

    # Save label map
    label_map_path = os.path.join(output_dir, "label_map.json")
    with open(label_map_path, "w") as f:
        json.dump(train_data.label_map, f, indent=2)
    print(f"Label map   → {label_map_path}")

    return model, eval_results


def main():
    parser = argparse.ArgumentParser(description="Train ST-EdgeAdaDet Layer 1 model")
    parser.add_argument("--images_dir",           required=True)
    parser.add_argument("--annotations_dir",      required=True)
    parser.add_argument("--val_images_dir",       required=True)
    parser.add_argument("--val_annotations_dir",  required=True)
    parser.add_argument("--output_dir",           default="outputs/")
    parser.add_argument("--epochs",               type=int,   default=50)
    parser.add_argument("--batch_size",           type=int,   default=16)
    parser.add_argument("--learning_rate",        type=float, default=0.08)
    parser.add_argument("--unfreeze_backbone",    action="store_true",
                        help="Unfreeze backbone for full fine-tuning")
    args = parser.parse_args()

    label_map = DEFAULT_LABEL_MAP

    train_data = load_data(args.images_dir, args.annotations_dir, label_map)
    val_data   = load_data(args.val_images_dir, args.val_annotations_dir, label_map)

    train(
        train_data=train_data,
        val_data=val_data,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        unfreeze_backbone=args.unfreeze_backbone,
    )

    print("\nDone. Next step: python export.py --saved_model_dir outputs/saved_model ...")


if __name__ == "__main__":
    main()
