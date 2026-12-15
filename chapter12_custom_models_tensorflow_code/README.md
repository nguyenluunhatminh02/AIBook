# Chapter 12 – Custom Models and Training with TensorFlow

This is a practical, runnable Python lab pack based on the topics and progression of Chapter 12 in *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow, 3rd Edition*.

The scripts are independently written teaching implementations, not verbatim copies of the book's code. They cover TensorFlow tensors and variables, autodiff, custom Keras components, custom layers and models, custom training loops, and TF Functions / AutoGraph.

## Environment

Recommended: Python 3.10–3.12 in a virtual environment. TensorFlow wheels depend on the Python version and operating system; install a TensorFlow release compatible with your Python version.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For optional plotting in your own experiments:

```bash
pip install matplotlib
```

## Labs

| File | Chapter 12 topics | What it demonstrates |
|---|---|---|
| `00_tensorflow_quick_tour.py` | A Quick Tour of TensorFlow | Tensors, broadcasting, variables, sparse/ragged/string tensors, TensorArray, sets, device listing |
| `01_gradient_tape_and_custom_gradients.py` | Computing Gradients Using Autodiff | `GradientTape`, watched constants, persistent/nested tapes, `stop_gradient`, `tf.custom_gradient` |
| `02_custom_huber_loss_and_serialization.py` | Custom Loss Functions | Function, closure, subclassed `Loss`, `get_config()`, save/load custom loss model |
| `03_custom_activations_initializers_regularizers_constraints.py` | Custom Keras Functions | Custom activation, initializer, regularizer, constraint and regularizer class |
| `04_custom_streaming_metrics.py` | Custom Metrics | Stateful Huber metric and streaming precision metric |
| `05_custom_layers_mydense_layernorm.py` | Custom Layers | `build()`, `add_weight()`, `call()`, config serialization, custom LayerNorm, multi-output layer |
| `06_custom_models_and_internal_losses.py` | Custom Models; Losses and Metrics Based on Model Internals | Subclassed model, reconstruction auxiliary loss, metric tracking |
| `07_custom_training_loop_regression.py` | Custom Training Loops | Manual minibatches, `GradientTape`, regularization losses, metrics, optimizer updates |
| `08_two_optimizers_wide_deep_training.py` | Custom Training Loops | Separate optimizers for wide and deep paths |
| `09_tf_function_autograph_and_rules.py` | TF Functions and Graphs | Tracing, graph loops, AutoGraph, variables and graph-safe random operations |
| `10_fashion_mnist_custom_training_loop.py` | Chapter exercise-style custom loop | Manual Fashion MNIST training and validation, metrics and test evaluation |
| `11_tf_function_training_epoch.py` | TF Function + Custom Training Loop | Compiles a complete training epoch using `@tf.function` |

Scripts that save model artifacts write them to `outputs/` relative to the current working directory: labs `02`, `05`, `06`, `07`, `08`, `10`, and `11`. Labs `00`, `01`, `03`, `04`, and `09` only print results and do not write files. Run commands from this folder.

## Suggested order

1. `00` – TensorFlow objects and operations.
2. `01` – Understand automatic differentiation before implementing training manually.
3. `02`–`04` – Customize losses, activations, initializers, regularizers, constraints, and metrics.
4. `05`–`06` – Build reusable layers and complete models.
5. `07`–`08` – Write custom training loops and use multiple optimizers.
6. `09`–`11` – Understand graph tracing and accelerate a training loop.

## Run examples

```bash
python 00_tensorflow_quick_tour.py
python 01_gradient_tape_and_custom_gradients.py
python 02_custom_huber_loss_and_serialization.py
python 05_custom_layers_mydense_layernorm.py
python 07_custom_training_loop_regression.py
python 08_two_optimizers_wide_deep_training.py
python 09_tf_function_autograph_and_rules.py
```

Fashion MNIST downloads through `tf.keras.datasets` on the first run:

```bash
python 10_fashion_mnist_custom_training_loop.py --epochs 3 --batch-size 64
```

For a smaller smoke run:

```bash
python 10_fashion_mnist_custom_training_loop.py --epochs 1 --limit-train 2000
```

## Important implementation notes

- TensorFlow is required for all labs except that Python syntax can be checked without TensorFlow installed.
- The custom model and metric examples use the current `reset_state()` spelling and Keras serialization conventions. If you use an older TensorFlow/Keras version, some minor API names may differ.
- `GradientTape` records only the operations needed for automatic differentiation. Keep the tape scope small, and use persistent tapes only when multiple gradient calculations are necessary.
- A custom training loop provides flexibility but is longer and easier to get wrong than `model.fit()`. Prefer `fit()` unless you need the control demonstrated in labs `07`, `08`, and `10`.
- The Fashion MNIST lab downloads data from Keras and therefore requires an internet connection on its first run.

## Source alignment

The pack follows the chapter's organization: TensorFlow overview and low-level objects; autodiff; custom losses, metrics, activations, initializers, regularizers and constraints; custom layers and models; losses based on model internals; manual training loops; and TF Functions / AutoGraph.
