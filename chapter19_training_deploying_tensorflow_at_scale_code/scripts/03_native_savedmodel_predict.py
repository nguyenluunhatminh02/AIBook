"""Lab 03 — call the exported serving_default signature without TF Serving."""
import argparse
import numpy as np

from common import MODELS_DIR, load_test_batch, require_tensorflow


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="mnist")
    parser.add_argument("--version", default="1")
    args = parser.parse_args()
    tf = require_tensorflow()
    path = MODELS_DIR / args.model_name / args.version
    model = tf.saved_model.load(str(path))
    predict_fn = model.signatures["serving_default"]
    images, labels = load_test_batch(5)
    result = predict_fn(inputs=tf.convert_to_tensor(images, dtype=tf.float32))
    probabilities = result["outputs"].numpy()
    print("True labels: ", labels.tolist())
    print("Predictions:", np.argmax(probabilities, axis=1).tolist())
    print("Probabilities shape:", probabilities.shape)
    print("First probability vector:", np.round(probabilities[0], 3))


if __name__ == "__main__":
    main()
