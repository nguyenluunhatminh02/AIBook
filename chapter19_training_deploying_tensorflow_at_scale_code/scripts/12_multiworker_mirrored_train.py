"""Lab 12 — MultiWorkerMirroredStrategy worker entry point (requires TF_CONFIG)."""
import json
import os
import tempfile

from common import build_mnist_model, load_mnist, require_tensorflow, seed_everything


def main():
    tf = require_tensorflow()
    raw_config = os.environ.get("TF_CONFIG")
    if not raw_config:
        raise SystemExit("Set TF_CONFIG for every worker before launching this script. See README.")
    config = json.loads(raw_config)
    print("TF_CONFIG task:", config.get("task", {}))
    strategy = tf.distribute.MultiWorkerMirroredStrategy()
    resolver = tf.distribute.cluster_resolver.TFConfigClusterResolver()
    print("Starting task:", resolver.task_type, "#", resolver.task_id)
    seed_everything(42)
    (x_train, y_train), (x_test, y_test) = load_mnist(sample_size=12000)
    global_batch_size = 128 * strategy.num_replicas_in_sync
    with strategy.scope():
        model = build_mnist_model()
    model.fit(x_train, y_train, epochs=3, batch_size=global_batch_size,
              validation_data=(x_test, y_test), verbose=2)
    # All workers participate in save to keep collective operations aligned;
    # only the chief's output is kept.
    is_chief = resolver.task_type == "chief" or (resolver.task_type == "worker" and resolver.task_id == 0)
    if is_chief:
        target = "artifacts/multiworker_model"
    else:
        target = tempfile.mkdtemp(prefix="tf_worker_model_")
    tf.saved_model.save(model, target)
    if not is_chief:
        tf.io.gfile.rmtree(target)
    print("Worker finished.")


if __name__ == "__main__":
    main()
