"""Lab 08 — export FP32, dynamic-range, and full-INT8 TFLite models."""
import argparse
from pathlib import Path

import numpy as np

from common import ARTIFACTS, load_mnist, require_tensorflow


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=str(ARTIFACTS / "mnist_v1.keras"))
    parser.add_argument("--calibration-size", type=int, default=200)
    args = parser.parse_args()
    tf = require_tensorflow()
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise SystemExit(f"Keras model not found: {model_path}. Run lab 01 first.")
    model = tf.keras.models.load_model(model_path)
    (x_train, _), _ = load_mnist(sample_size=max(args.calibration_size, 1))
    out_dir = ARTIFACTS / "tflite"
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = {}
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    variants["fp32"] = converter.convert()

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    variants["dynamic_range"] = converter.convert()

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    def representative_dataset():
        for image in x_train[:args.calibration_size]:
            yield [np.expand_dims(image, axis=0).astype(np.float32)]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    variants["full_int8"] = converter.convert()

    for name, data in variants.items():
        path = out_dir / f"mnist_{name}.tflite"
        path.write_bytes(data)
        print(f"{name:14s}: {len(data):>10,} bytes -> {path}")
    print("Note: full INT8 conversion requires representative calibration data.")


if __name__ == "__main__":
    main()
