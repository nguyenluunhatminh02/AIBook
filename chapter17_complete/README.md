# Chapter 17 — Autoencoders, GANs, and Diffusion Models

Practical code package based on Chapter 17 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 3rd Edition* by Aurélien Géron. Code is written as original implementations aligned with the chapter's concepts and examples.

## What's included

| Lesson | Topic | Main implementation |
|---|---|---|
| 17.1 | Efficient representations; undercomplete/stacked AEs; tied weights; pretraining concepts | `lessons/lesson_17_1_autoencoders.py` |
| 17.2 | Convolutional and recurrent autoencoders | `lessons/lesson_17_2_conv_recurrent.py` |
| 17.3 | Denoising and sparse autoencoders (L1 and KL sparsity) | `lessons/lesson_17_3_denoising_sparse.py` |
| 17.4 | Variational autoencoders, sampling, generation, interpolation | `lessons/lesson_17_4_vae.py` |
| 17.5 | GAN, DCGAN, experience replay, conditional DCGAN extension | `lessons/lesson_17_5_gan_dcgan.py` |
| 17.5b | Progressive growing and StyleGAN components (fade-in, minibatch stddev, equalized dense, pixelwise norm, AdaIN, noise injection) | `lessons/lesson_17_5_gan_variants.py` |
| 17.6 | DDPM forward/reverse diffusion and time-conditioned noise predictor | `lessons/lesson_17_6_ddpm.py` |
| 17.7 | Code-oriented end-of-chapter exercises 10 and 12 (exercise 11 VAE generation is in 17.4) | `lessons/lesson_17_7_exercises.py` |

Each lesson has a Jupyter notebook under `notebooks/`; the additional StyleGAN/Progressive-GAN component demo has its own notebook. Shared code lives in `common.py`.

## Environment

Recommended: Python 3.10–3.12. The examples use TensorFlow/Keras, NumPy, and Matplotlib. A CPU run is possible with the reduced defaults; a GPU is helpful for GAN and DDPM training.

```bash
cd chapter17_complete
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Fashion-MNIST is loaded by `tf.keras.datasets.fashion_mnist.load_data()`. The first run downloads it and caches it in the Keras dataset cache (Internet required once).

## Run lessons

Run the scripts from the package root:

```bash
python run_chapter17.py --lesson 17.1 --train-limit 6000 --epochs 3
python run_chapter17.py --lesson 17.2 --train-limit 6000 --epochs 3
python run_chapter17.py --lesson 17.3 --train-limit 6000 --epochs 3
python run_chapter17.py --lesson 17.4 --train-limit 6000 --epochs 3
python run_chapter17.py --lesson 17.5 --mode dcgan --train-limit 6000 --epochs 2
python run_chapter17.py --lesson 17.5 --mode dcgan --train-limit 6000 --epochs 2 --replay-capacity 300
python run_chapter17.py --lesson 17.6 --train-limit 6000 --epochs 2 --timesteps 100
```

Open `notebooks/lesson_17_5_gan_variants.ipynb` to inspect the progressive fade-in and StyleGAN building blocks. The compact 32×32 StyleGAN-inspired generator is an educational architecture demo, not a complete high-resolution training recipe.

Or run notebooks one by one:

```bash
jupyter lab
```

## Recommended learning order

1. Open `notebooks/lesson_17_1_autoencoders.ipynb` and run cell by cell.
2. Continue with convolutional/recurrent and constrained autoencoders (17.2–17.3).
3. Study the VAE reparameterization trick and KL loss in 17.4.
4. Train a small dense GAN, then DCGAN, and inspect generated samples and loss curves in 17.5.
5. Study the DDPM cosine schedule, forward noising, noise prediction, and reverse sampling in 17.6.
6. Complete the exercises using 17.7 and `EXERCISE_SOLUTIONS.md`.

## Important notes

- The book uses Fashion-MNIST for its main autoencoder, GAN, and diffusion examples. The package follows that choice.
- The default `train_limit` and epoch values are deliberately reduced for a first CPU run. Increase them gradually after confirming the pipeline works.
- GAN training is unstable by nature; different seeds and settings can produce very different results. Do not treat one run as a guarantee.
- DDPM generation requires one model call per reverse timestep. The default `T=200` is a teaching configuration; `--book-scale` in the DDPM script uses the book's improved cosine schedule setup with `T=4000`, which is much slower.
- The conditional DCGAN is an exercise extension aligned with Exercise 12, not a claim that the book's primary DCGAN example is conditional.
- TensorFlow training was not executed in the build environment because TensorFlow was unavailable there. See `CHAPTER17_RESULTS.md` for exact validation scope.

## Outputs

Figures, model checkpoints, and history JSON files are written to `outputs/`. Existing files are overwritten when a lesson is rerun with the same output names.

## Lightweight validation (no TensorFlow required)

```bash
python tests/self_test.py
python validate_package.py
```

## Files

- `EXERCISE_SOLUTIONS.md`: concise worked answers to all 12 chapter exercises.
- `CHAPTER17_RESULTS.md`: what was actually validated and what was not run.
- `interactive_chapter17_overview.html`: browser-based conceptual visualizer for autoencoder bottlenecks and DDPM forward noise.

## Notebook index

- `notebooks/lesson_17_1_autoencoders.ipynb`
- `notebooks/lesson_17_2_conv_recurrent.ipynb`
- `notebooks/lesson_17_3_denoising_sparse.ipynb`
- `notebooks/lesson_17_4_vae.ipynb`
- `notebooks/lesson_17_5_gan_dcgan.ipynb`
- `notebooks/lesson_17_5_gan_variants.ipynb`
- `notebooks/lesson_17_6_ddpm.ipynb`
- `notebooks/lesson_17_7_exercises.ipynb`

## Core Python files

- `lessons/lesson_17_1_autoencoders.py`
- `lessons/lesson_17_2_conv_recurrent.py`
- `lessons/lesson_17_3_denoising_sparse.py`
- `lessons/lesson_17_4_vae.py`
- `lessons/lesson_17_5_gan_dcgan.py`
- `lessons/lesson_17_5_gan_variants.py`
- `lessons/lesson_17_6_ddpm.py`
- `lessons/lesson_17_7_exercises.py`
