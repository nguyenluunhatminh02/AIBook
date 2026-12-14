"""Lab 09 — compare Keras and TFLite predictions and inspect quantized IO."""
import argparse
from pathlib import Path
import numpy as np

from common import ARTIFACTS, load_mnist, require_tensorflow


def dequantize(values, detail):
    scale, zero_point = detail["quantization"]
    if scale == 0:
        return values.astype(np.float32)
    return (values.astype(np.float32) - zero_point) * scale


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keras-model", default=str(ARTIFACTS / "mnist_v1.keras"))
    parser.add_argument("--variant", choices=["fp32", "dynamic_range", "full_int8"], default="full_int8")
    args = parser.parse_args()
    tf = require_tensorflow()
    model_path = Path(args.keras_model)
    lite_path = ARTIFACTS / "tflite" / f"mnist_{args.variant}.tflite"
    if not model_path.exists() or not lite_path.exists():
        raise SystemExit("Missing model. Run labs 01 and 08 first.")
    (_, _), (x_test, y_test) = load_mnist(sample_size=1)
    keras_model = tf.keras.models.load_model(model_path)
    images = x_test[:32]
    keras_probs = keras_model.predict(images, verbose=0)

    interpreter = tf.lite.Interpreter(model_path=str(lite_path))
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    outputs = []
    for image in images:
        batch = np.expand_dims(image, 0)
        if input_detail["dtype"] == np.int8:
            scale, zero = input_detail["quantization"]
            batch = np.round(batch / scale + zero).clip(-128, 127).astype(np.int8)
        else:
            batch = batch.astype(input_detail["dtype"])
        interpreter.set_tensor(input_detail["index"], batch)
        interpreter.invoke()
        raw = interpreter.get_tensor(output_detail["index"])
        if output_detail["dtype"] == np.int8:
            raw = dequantize(raw, output_detail)
        outputs.append(raw[0])
    lite_probs = np.asarray(outputs)
    print("Variant:", args.variant)
    print("Input dtype:", input_detail["dtype"], "quantization:", input_detail["quantization"])
    print("Output dtype:", output_detail["dtype"], "quantization:", output_detail["quantization"])
    print("True labels:", y_test[:len(images)].tolist())
    print("Keras predictions:", keras_probs.argmax(axis=1).tolist())
    print("TFLite predictions:", lite_probs.argmax(axis=1).tolist())
    print("Top-1 agreement:", float(np.mean(keras_probs.argmax(1) == lite_probs.argmax(1))))
    print("Mean absolute probability difference:", float(np.mean(np.abs(keras_probs - lite_probs))))


if __name__ == "__main__":
    main()
