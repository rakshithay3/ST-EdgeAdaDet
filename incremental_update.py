"""
incremental_update.py — ST-EdgeAdaDet
Step 6+7: Train LoRA adapter for new appliance class using user feedback

Usage:
    python incremental_update.py \
        --base_saved_model outputs/saved_model \
        --feedback_dir feedback_data/ \
        --new_class air_fryer \
        --label_map_path outputs/label_map.json \
        --output_path outputs/appliance_detector_updated_int8.tflite
"""

import argparse
import json
import os
import glob
import numpy as np
from pathlib import Path


# ── LoRA Adapter ─────────────────────────────────────────────────────────────

def build_lora_adapter_model(base_model, num_classes: int, lora_rank: int = 8):
    """
    Attach a LoRA adapter on top of the base feature extractor
    plus a new classification head.
    """
    import tensorflow as tf

    class LoRAAdapter(tf.keras.layers.Layer):
        def __init__(self, rank: int, alpha: float = 16.0, **kwargs):
            super().__init__(**kwargs)
            self.rank  = rank
            self.scale = alpha / rank

        def build(self, input_shape):
            C = int(input_shape[-1])
            self.A = self.add_weight("A", shape=(C, self.rank),
                                     initializer="random_normal", trainable=True)
            self.B = self.add_weight("B", shape=(self.rank, C),
                                     initializer="zeros", trainable=True)

        def call(self, x):
            return x + tf.matmul(tf.matmul(x, self.A), self.B) * self.scale

    inp     = tf.keras.Input(shape=(320, 320, 3), name="image")
    features = base_model(inp, training=False)  # frozen
    adapted  = LoRAAdapter(rank=lora_rank, name="lora")(features)
    pooled   = tf.keras.layers.GlobalAveragePooling2D()(adapted)
    out      = tf.keras.layers.Dense(num_classes, name="class_head")(pooled)

    model = tf.keras.Model(inputs=inp, outputs=out)

    # Freeze base, only adapter + head trainable
    for layer in model.layers:
        if layer.name not in ("lora", "class_head"):
            layer.trainable = False

    trainable = sum(np.prod(v.shape) for v in model.trainable_variables)
    total     = sum(np.prod(v.shape) for v in model.variables)
    print(f"  Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")
    return model


# ── Dataset helpers ──────────────────────────────────────────────────────────

def load_images_for_class(class_dir: str, label_idx: int,
                           input_size: int = 320, max_samples: int = 200):
    """Load all images in a feedback class directory."""
    import tensorflow as tf

    paths = []
    for ext in ["*.jpg", "*.jpeg", "*.png"]:
        paths.extend(glob.glob(os.path.join(class_dir, ext)))
    paths = paths[:max_samples]

    if not paths:
        raise FileNotFoundError(f"No images found in {class_dir}")
    print(f"  {os.path.basename(class_dir)}: {len(paths)} images (label={label_idx})")

    imgs = []
    for p in paths:
        raw = tf.io.read_file(p)
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, [input_size, input_size])
        img = tf.cast(img, tf.float32) / 255.0
        imgs.append(img.numpy())

    labels = np.full(len(imgs), label_idx, dtype=np.int32)
    return np.array(imgs, dtype=np.float32), labels


def build_replay_buffer(feedback_dir: str, existing_classes: list[str],
                         samples_per_class: int = 8, input_size: int = 320):
    """Load a small number of old-class examples to prevent forgetting."""
    import tensorflow as tf

    all_imgs, all_labels = [], []
    for idx, cls in enumerate(existing_classes):
        cls_dir = os.path.join(feedback_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        paths = glob.glob(os.path.join(cls_dir, "*.jpg"))[:samples_per_class]
        for p in paths:
            raw = tf.io.read_file(p)
            img = tf.image.decode_image(raw, channels=3, expand_animations=False)
            img = tf.image.resize(img, [input_size, input_size])
            img = tf.cast(img, tf.float32) / 255.0
            all_imgs.append(img.numpy())
            all_labels.append(idx)

    if not all_imgs:
        return None, None
    print(f"  Replay buffer: {len(all_imgs)} samples from {len(existing_classes)} existing classes")
    return np.array(all_imgs, dtype=np.float32), np.array(all_labels, dtype=np.int32)


# ── Training ─────────────────────────────────────────────────────────────────

def train_adapter(
    base_saved_model_dir: str,
    feedback_dir: str,
    new_class: str,
    existing_classes: list[str],
    output_path: str,
    lora_rank: int = 8,
    epochs: int = 25,
    batch_size: int = 8,
    learning_rate: float = 1e-3,
):
    import tensorflow as tf

    all_classes = existing_classes + [new_class]
    num_classes  = len(all_classes)
    new_idx      = num_classes - 1

    print(f"\nAll classes ({num_classes}): {all_classes}")

    # 1. Load base model (feature extractor only — no detection head)
    print("\nLoading base model...")
    base = tf.saved_model.load(base_saved_model_dir)
    # Freeze all base variables
    for var in base.trainable_variables:
        var._trainable = False  # noqa

    model = build_lora_adapter_model(base, num_classes=num_classes, lora_rank=lora_rank)

    # 2. Load new class examples
    print("\nLoading training data...")
    new_dir = os.path.join(feedback_dir, new_class)
    new_imgs, new_labels = load_images_for_class(new_dir, label_idx=new_idx)

    # 3. Replay buffer (old classes)
    rep_imgs, rep_labels = build_replay_buffer(
        feedback_dir, existing_classes, samples_per_class=8
    )

    # 4. Combine and create dataset
    if rep_imgs is not None:
        all_imgs   = np.concatenate([new_imgs, rep_imgs], axis=0)
        all_labels = np.concatenate([new_labels, rep_labels], axis=0)
    else:
        all_imgs   = new_imgs
        all_labels = new_labels

    # Augmentation: random horizontal flip
    def augment(img, label):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, max_delta=0.1)
        img = tf.clip_by_value(img, 0.0, 1.0)
        return img, label

    dataset = tf.data.Dataset.from_tensor_slices((all_imgs, all_labels))
    dataset = dataset.shuffle(500).map(augment).batch(batch_size).prefetch(2)

    # 5. Compile and train
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    print(f"\nTraining adapter ({epochs} epochs, {len(all_imgs)} total samples)...")
    history = model.fit(dataset, epochs=epochs, verbose=1)

    final_acc = history.history["accuracy"][-1]
    print(f"\nFinal training accuracy: {final_acc:.2%}")

    # 6. Export to INT8 TFLite
    print("\nExporting to INT8 TFLite...")

    def rep_data_gen():
        for i in range(0, min(100, len(all_imgs)), batch_size):
            batch = all_imgs[i:i+batch_size]
            for img in batch:
                yield [np.expand_dims(img, 0).astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type  = tf.float32
    converter.inference_output_type = tf.float32

    tflite_model = converter.convert()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_model)

    size_mb = len(tflite_model) / 1e6
    print(f"Saved updated model → {output_path}  ({size_mb:.1f} MB)")

    # 7. Save updated label map
    lm_path = str(Path(output_path).parent / "label_map_updated.json")
    with open(lm_path, "w") as f:
        json.dump({str(i+1): cls for i, cls in enumerate(all_classes)}, f, indent=2)
    print(f"Updated label map  → {lm_path}")


def main():
    parser = argparse.ArgumentParser(description="Incremental LoRA update for new appliance class")
    parser.add_argument("--base_saved_model",  required=True)
    parser.add_argument("--feedback_dir",      required=True,
                        help="Root dir with one sub-folder per class containing images")
    parser.add_argument("--new_class",         required=True,
                        help="Name of the new appliance class to add")
    parser.add_argument("--label_map_path",    required=True)
    parser.add_argument("--output_path",       default="outputs/appliance_detector_updated_int8.tflite")
    parser.add_argument("--lora_rank",         type=int,   default=8)
    parser.add_argument("--epochs",            type=int,   default=25)
    parser.add_argument("--batch_size",        type=int,   default=8)
    parser.add_argument("--learning_rate",     type=float, default=1e-3)
    args = parser.parse_args()

    with open(args.label_map_path) as f:
        raw = json.load(f)
    existing_classes = [raw[k] for k in sorted(raw, key=lambda x: int(x))]

    train_adapter(
        base_saved_model_dir=args.base_saved_model,
        feedback_dir=args.feedback_dir,
        new_class=args.new_class,
        existing_classes=existing_classes,
        output_path=args.output_path,
        lora_rank=args.lora_rank,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )


if __name__ == "__main__":
    main()
