# Chapter 11 – Training Deep Neural Networks

A runnable study pack aligned to Chapter 11 of *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow (3rd Edition)*. The examples are independently written teaching labs, not copied textbook source code.

## Chapter coverage

This chapter addresses the problems that arise when training deeper neural networks: vanishing/exploding gradients, limited labeled data, slow optimization, and overfitting. The scripts cover the chapter's main techniques:

- Gradient flow diagnostics and initialization: Glorot/Xavier, He/Kaiming, and LeCun.
- Activation functions: sigmoid, tanh, ReLU, Leaky ReLU concepts, ELU, SELU, Swish, and GELU.
- Batch Normalization and gradient clipping.
- Reusing pretrained layers (transfer learning), unsupervised pretraining, and an autoencoder-based example.
- Faster optimizers: Momentum, Nesterov, AdaGrad, RMSprop, Adam, Nadam, and AdamW.
- Learning-rate range test and schedules: exponential, performance-based (`ReduceLROnPlateau`), and a simple 1cycle-style callback.
- Regularization: L1/L2, Dropout, AlphaDropout, and Max-Norm.
- Monte Carlo Dropout for uncertainty estimates.
- An integrated MLP training template with checkpointing, early stopping, and TensorBoard.

## Files

| File | Topic | Requires TensorFlow? |
|---|---|---:|
| `00_numpy_gradient_diagnostics.py` | Chain-rule gradient shrinkage/explosion; activation and initialization diagnostics | No |
| `01_activations_and_initializers.py` | Activation curves and MLP comparison with matched initializers | Yes |
| `02_batch_normalization_and_gradient_clipping.py` | Batch Normalization and clipping comparison | Yes |
| `03_transfer_learning_fashion_mnist.py` | Pretrain on 10 classes, reuse hidden layers for an 8-class task, then fine-tune | Yes |
| `04_unsupervised_pretraining_autoencoder.py` | Unsupervised autoencoder pretraining and encoder reuse | Yes |
| `05_faster_optimizers_comparison.py` | Momentum, Nesterov, AdaGrad, RMSprop, Adam, Nadam, AdamW | Yes |
| `06_learning_rate_schedules_and_finder.py` | LR range test, exponential schedule, ReduceLROnPlateau, 1cycle-style schedule | Yes |
| `07_regularization_l1_l2_dropout_alpha_maxnorm.py` | L1/L2, Dropout, AlphaDropout, Max-Norm, EarlyStopping | Yes |
| `08_monte_carlo_dropout_uncertainty.py` | Repeated stochastic predictions and predictive uncertainty | Yes |
| `09_deep_mlp_training_template.py` | He init, BatchNorm, AdamW, ModelCheckpoint, EarlyStopping, TensorBoard | Yes |

Generated plots, models, logs, and `.npz` files are written into an `outputs/` directory by default.

## Linux setup

Python 3.10 or 3.11 is recommended for a straightforward TensorFlow setup. Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the NumPy/plotting dependencies (needed for lab 00):

```bash
pip install -r requirements-core.txt
```

Install TensorFlow and scikit-learn for the remaining labs:

```bash
pip install -r requirements-tensorflow.txt
```

Check your installation:

```bash
python - <<'PY'
import numpy, matplotlib, sklearn, tensorflow as tf
print("NumPy:", numpy.__version__)
print("Matplotlib:", matplotlib.__version__)
print("scikit-learn:", sklearn.__version__)
print("TensorFlow:", tf.__version__)
print("Visible GPUs:", tf.config.list_physical_devices("GPU"))
PY
```

TensorFlow/Keras datasets such as Fashion-MNIST are fetched by Keras the first time a script is run, so the first run needs internet access. You can use a smaller training subset through each script's `--train-limit` option where available.

## Run the labs

Start with the NumPy-only foundations:

```bash
python 00_numpy_gradient_diagnostics.py
```

Then continue in chapter order:

```bash
python 01_activations_and_initializers.py
python 02_batch_normalization_and_gradient_clipping.py
python 03_transfer_learning_fashion_mnist.py
python 04_unsupervised_pretraining_autoencoder.py
python 05_faster_optimizers_comparison.py
python 06_learning_rate_schedules_and_finder.py
python 07_regularization_l1_l2_dropout_alpha_maxnorm.py
python 08_monte_carlo_dropout_uncertainty.py
python 09_deep_mlp_training_template.py
```

For example, reduce runtime during an initial check:

```bash
python 02_batch_normalization_and_gradient_clipping.py --epochs 2 --train-limit 4000
python 09_deep_mlp_training_template.py --epochs 3 --train-limit 5000
```

Open TensorBoard for lab 09:

```bash
tensorboard --logdir outputs/tensorboard_logs
```

Then open the local address printed by TensorBoard in your browser.

## Important notes

1. Training scores vary with TensorFlow/Keras version, hardware, random initialization, and the number of epochs. The scripts print the results generated on your machine rather than promising a fixed score.
2. Fashion-MNIST is downloaded by Keras. No dataset is bundled in this ZIP.
3. Lab 03 deliberately uses disjoint source and target portions of the provided training split to demonstrate layer reuse; it is a teaching setup, not a benchmark comparison.
4. Lab 04 pretrains an autoencoder on images without using their class labels, then attaches a classifier and uses labels for the supervised stage.
5. Lab 06's 1cycle callback is a compact teaching implementation. It is intended for experimentation, not as a drop-in reproduction of every detail of the original 1cycle method.
6. The SELU/self-normalizing setup has conditions: standardized inputs, LeCun-normal initialization, and a plain dense stack. AlphaDropout is used rather than ordinary Dropout in that example.
7. The book cautions against using ordinary L2 regularization together with Adam and its variants; use AdamW when weight decay is desired with Adam-style optimization. Lab 07 uses Nesterov SGD for its L1/L2 case.
8. Monte Carlo Dropout activates Dropout during repeated inference passes. If a model also has BatchNormalization, do not force the entire model into training mode; use an MC-Dropout layer for dropout alone, as described in the script.

## Chapter 11 learning sequence

Suggested order: `00` foundations → `01` initializers/activations → `02` gradient stabilization → `03–04` reuse/pretraining → `05–06` optimization → `07–08` regularization and uncertainty → `09` integrated training workflow.
