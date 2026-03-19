"""
export.py — ST-EdgeAdaDet
Step 3: Export trained model to INT8 TFLite (~3.5 MB)

Usage:
    python export.py --saved_model_dir outputs/saved_model \
                     --val_images_dir data/val/images \
                     --output_path outputs/appliance_detector_int8.tflite
"""

import argparse
import os
import glob
import numpy as np
from pathlib import Path


def load_calibration_images(images_dir: str, n: int = 100, size: int = 320):
    """Load images for INT8 calibration representative dataset."""
    import tensorflow as tf

    exts = ["*.jpg", "*.jpeg", "*.png"]
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(images_dir, ext)))
    paths = paths[:n]

    if not paths:
        raise FileNotFoundError(f"No images found in {images_dir}")

    print(f"  Using {len(paths)} calibration images from {images_dir}")

    def generator():
        for p in paths:
            raw = tf.io.read_file(p)
            img = tf.image.decode_image(raw, channels=3, expand_animations=False)
            img = tf.image.resize(img, [size, size])
            img = tf.cast(img, tf.float32) / 255.0
            yield [tf.expand_dims(img, 0)]

    return generator


def export_int8(
    saved_model_dir: str,
    output_path: str,
    calibration_images_dir: str,
    input_size: int = 320,
):
    """Convert SavedModel to INT8 TFLite."""
    import tensorflow as tf

    print(f"Loading SavedModel from {saved_model_dir} ...")
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)

    # INT8 post-training quantization
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = load_calibration_images(
        calibration_images_dir, n=100, size=input_size
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type  = tf.uint8
    converter.inference_output_type = tf.float32  # keep outputs as float for thresholding

    print("Quantizing to INT8 (this takes a few minutes)...")
    tflite_model = converter.convert()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_model)

    size_mb = len(tflite_model) / 1e6
    print(f"\nExported: {output_path}  ({size_mb:.1f} MB)")
    return output_path


def validate_tflite(model_path: str):
    """Quick sanity check — load model and run a dummy inference."""
    import tensorflow as tf

    print(f"\nValidating {model_path} ...")
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()

    inp_details = interpreter.get_input_details()
    out_details = interpreter.get_output_details()

    print(f"  Input  : {inp_details[0]['name']}  shape={inp_details[0]['shape']}  dtype={inp_details[0]['dtype']}")
    for o in out_details:
        print(f"  Output : {o['name']}  shape={o['shape']}  dtype={o['dtype']}")

    # Run dummy inference
    dummy = np.zeros(inp_details[0]["shape"], dtype=inp_details[0]["dtype"])
    interpreter.set_tensor(inp_details[0]["index"], dummy)
    interpreter.invoke()
    print("  Dummy inference: OK")


def main():
    parser = argparse.ArgumentParser(description="Export ST-EdgeAdaDet to INT8 TFLite")
    parser.add_argument("--saved_model_dir",      required=True)
    parser.add_argument("--val_images_dir",       required=True,
                        help="Images used for INT8 calibration (val set is fine)")
    parser.add_argument("--output_path",          default="outputs/appliance_detector_int8.tflite")
    parser.add_argument("--input_size",           type=int, default=320)
    args = parser.parse_args()

    output_path = export_int8(
        saved_model_dir=args.saved_model_dir,
        output_path=args.output_path,
        calibration_images_dir=args.val_images_dir,
        input_size=args.input_size,
    )
    validate_tflite(output_path)
    print("\nDone. Next step: python calibrate.py --model_path", output_path)


if __name__ == "__main__":
    main()
