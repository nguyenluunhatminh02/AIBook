# Chapter 17 — Validation Record

## Static validation completed

The package was validated in an environment where TensorFlow was not installed:

- 14 Python files passed bytecode compilation.
- All 9 lesson/helper modules imported without invoking TensorFlow training.
- All 8 Jupyter notebooks passed `nbformat` validation.
- Every Python code cell in all 8 notebooks passed Python syntax compilation.
- The NumPy-only DDPM cosine schedule test passed: array lengths, alpha/beta bounds, monotonically decreasing cumulative signal, and terminal signal level.
- Synthetic sequence generation for the recurrent autoencoder passed shape and finite-value checks.

## What was not run

TensorFlow is not installed in the package-building environment. Therefore, the neural-network training runs (linear/stacked/convolutional/recurrent/denoising/sparse autoencoders, VAE, GAN/DCGAN/StyleGAN components, and DDPM) were **not** executed here. No reconstruction score, classifier accuracy, GAN sample-quality score, diffusion sample-quality score, or training-time result is claimed as measured. Install `requirements.txt` and run the notebooks/scripts on your Linux machine to perform those experiments.

## Recommended first-run settings

The examples use small Fashion-MNIST subsets and short training durations to keep a first run manageable. These are teaching configurations, not attempts to reproduce the book's full-quality generated images. DDPM defaults to `T=200`; the book-scale cosine schedule option uses `T=4000` and is substantially slower.

## Static-only check commands

```bash
python validate_package.py
python tests/self_test.py
```
