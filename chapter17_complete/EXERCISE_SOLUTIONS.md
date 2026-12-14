# Chapter 17 — Exercise Guide and Worked Answers

These notes follow the 12 end-of-chapter exercises in *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 3rd ed.* They are explanatory answers and original practice implementations, not reproduced book solutions.

## 1. Main tasks of autoencoders

Autoencoders learn latent representations without labels. Common uses include dimensionality reduction/visualization, feature extraction, unsupervised pretraining, denoising, anomaly detection through reconstruction error, and (for generative variants such as VAEs) sampling new data.

## 2. Plenty of unlabeled data, only a few thousand labels

Train an autoencoder on all available training images without labels. Then reuse the encoder layers to initialize a classifier. Fine-tune the classifier using the small labeled subset. Compare against the same classifier trained from random initialization, using a held-out validation/test set. Exercise 10 in `lessons/lesson_17_7_exercises.py` implements this comparison.

## 3. Is perfect reconstruction sufficient?

No. An overpowered autoencoder may memorize or learn an unhelpful near-identity mapping. Evaluate on held-out examples, inspect reconstructions and latent representations, test downstream tasks, and check whether the representation generalizes. Reconstruction error alone is not proof of useful features.

## 4. Undercomplete vs overcomplete

An undercomplete autoencoder has a coding layer with fewer dimensions than the input. Its bottleneck forces compression; if too small, useful information is lost (underfitting). An overcomplete autoencoder has as many or more coding units than input dimensions. Without constraints it can learn an identity mapping or memorize, so use sparsity, denoising, or other regularization.

## 5. Tied weights

For a symmetric dense autoencoder, decoder kernels can reuse the transpose of the corresponding encoder kernels: `W_decoder = W_encoder.T`. This reduces the number of independent parameters, can reduce overfitting, and imposes symmetry. See `build_tied_autoencoder()` in lesson 17.1.

## 6. Generative model and generative autoencoder

A generative model learns a data distribution and can sample new instances. A variational autoencoder (VAE) is a generative autoencoder: it regularizes latent codes toward a prior distribution (commonly a standard Gaussian), then samples a latent vector and decodes it.

## 7. GAN and applications

A GAN has a generator that maps random latent codes to synthetic samples and a discriminator that distinguishes real training samples from generated samples. Applications include image synthesis, image-to-image translation, data augmentation, and super-resolution. The chapter's practical examples focus on Fashion-MNIST images and DCGANs.

## 8. Main GAN training difficulties

Training is a minimax game and can be unstable. Common difficulties include mode collapse (low diversity), oscillating losses/parameters, sensitivity to hyperparameters and learning rates, and an unbalanced generator/discriminator. The chapter discusses experience replay and mini-batch discrimination as techniques that can encourage diversity or reduce discriminator overfitting to the latest generator outputs. It then introduces DCGAN, progressive growing, and StyleGAN ideas. The code package provides a simple experience-replay buffer, minibatch-standard-deviation layer, progressive fade-in utility, and compact StyleGAN-inspired components; these are educational implementations, not a guarantee of stable training or a full production StyleGAN.

## 9. Diffusion model strengths and limitation

A DDPM learns to predict noise added to training examples at different time steps. Starting from Gaussian noise, it repeatedly removes a small amount of noise to generate a new sample. The chapter emphasizes image quality/diversity and relative ease of training compared with GANs; the principal limitation is slow generation because the reverse process requires many model evaluations.

## 10. Denoising AE pretraining

Implemented in `lessons/lesson_17_7_exercises.py` (`exercise_10_pretraining`). It trains a denoising autoencoder on unlabeled Fashion-MNIST training images, transfers the encoder's dense layers into a classifier, and compares test accuracy with a randomly initialized classifier trained on only 500 labels. The result depends on the subset, seed, training duration, and hardware.

## 11. Train a VAE and generate images

Implemented in `lessons/lesson_17_4_vae.py`. The encoder predicts `z_mean` and `z_log_var`, a Sampling layer uses the reparameterization trick, and the decoder maps sampled latent codes back to images. The script saves reconstructions, generated samples, and a simple latent-space interpolation grid.

## 12. Train a DCGAN, add experience replay, make it conditional

The DCGAN is implemented in `lessons/lesson_17_5_gan_dcgan.py`; enable a replay buffer with `--replay-capacity`. A conditional DCGAN architecture and training loop are implemented in `build_conditional_dcgan()` and `train_conditional_gan()`, and invoked from `exercise_12_conditional_dcgan()` in lesson 17.7. GAN outcomes are stochastic and may require tuning.

### Example commands

```bash
# Exercise 10: denoising pretraining vs scratch with 500 labels
python -m lessons.lesson_17_7_exercises --exercise 10 --train-limit 12000 --epochs 5

# Exercise 12: DCGAN with a replay buffer
python run_chapter17.py --lesson 17.5 --mode dcgan --epochs 5 --replay-capacity 500

# Conditional DCGAN exercise
python -m lessons.lesson_17_7_exercises --exercise 12 --train-limit 12000 --epochs 5
```
