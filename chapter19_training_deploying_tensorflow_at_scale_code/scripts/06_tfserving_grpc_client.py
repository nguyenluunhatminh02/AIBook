"""Lab 06 — call TensorFlow Serving's binary gRPC Predict API."""
import argparse
import numpy as np

from common import load_test_batch, require_tensorflow


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="localhost:8500")
    parser.add_argument("--model-name", default="mnist")
    parser.add_argument("--version", type=int, default=0,
                        help="0 means server-selected latest version")
    args = parser.parse_args()
    try:
        import grpc
        from tensorflow_serving.apis import predict_pb2, prediction_service_pb2_grpc
    except ImportError as exc:
        raise SystemExit("Install optional gRPC dependencies: pip install -r requirements-serving.txt") from exc

    tf = require_tensorflow()
    images, labels = load_test_batch(3)
    request = predict_pb2.PredictRequest()
    request.model_spec.name = args.model_name
    request.model_spec.signature_name = "serving_default"
    if args.version > 0:
        request.model_spec.version.value = args.version
    request.inputs["inputs"].CopyFrom(tf.make_tensor_proto(images, dtype=tf.float32))

    with grpc.insecure_channel(args.host) as channel:
        stub = prediction_service_pb2_grpc.PredictionServiceStub(channel)
        response = stub.Predict(request, timeout=30.0)
    probabilities = tf.make_ndarray(response.outputs["outputs"])
    print("True labels:", labels.tolist())
    print("Predicted:", np.argmax(probabilities, axis=1).tolist())
    print("Probabilities:\n", np.round(probabilities, 3))


if __name__ == "__main__":
    main()
