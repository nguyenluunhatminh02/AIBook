from pathlib import Path
import nbformat as nbf
ROOT = Path(__file__).resolve().parent

notebooks = {
"lesson_17_1_autoencoders.ipynb": {
 "title": "17.1 — Autoencoders: efficient representations, stacked AEs, tied weights",
 "intro": "Bài này học encoder/decoder, latent coding, undercomplete AE, stacked AE và weight tying. Autoencoder được train theo kiểu self-supervised: input cũng là target. Example dùng Fashion-MNIST.",
 "cells": [
  "from lessons.lesson_17_1_autoencoders import build_stacked_autoencoder, build_tied_autoencoder\nfrom common import load_fashion_mnist, OUTPUTS, plot_image_grid\nimport tensorflow as tf",
  "(X_train, y_train), (X_test, y_test) = load_fashion_mnist(train_limit=8000, test_limit=1000)\nprint('X_train:', X_train.shape, 'X_test:', X_test.shape)\nplot_image_grid(X_train[:10], OUTPUTS / 'nb_17_1_inputs.png', 'Fashion-MNIST inputs')",
  "autoencoder, encoder = build_stacked_autoencoder(coding_dim=30)\nautoencoder.compile(optimizer='nadam', loss='mse')\nautoencoder.summary()",
  "history = autoencoder.fit(X_train, X_train, epochs=3, batch_size=128, validation_split=0.1, verbose=2)",
  "reconstructions = autoencoder.predict(X_test[:10], verbose=0)\ncodings = encoder.predict(X_test[:100], verbose=0)\nprint('Latent shape:', codings.shape)\nplot_image_grid(reconstructions, OUTPUTS / 'nb_17_1_reconstructions.png', 'Stacked AE reconstructions')",
  "tied_ae = build_tied_autoencoder(coding_dim=30)\nprint('Untied params:', autoencoder.count_params())\nprint('Tied params:', tied_ae.count_params())"
 ]},
"lesson_17_2_conv_recurrent.ipynb": {
 "title": "17.2 — Convolutional and recurrent autoencoders",
 "intro": "CNN autoencoders preserve spatial structure in images. Recurrent autoencoders encode/decode sequences using recurrent layers. Here we use Fashion-MNIST and synthetic sine-wave sequences.",
 "cells": [
  "from lessons.lesson_17_2_conv_recurrent import build_conv_autoencoder, build_recurrent_autoencoder, make_sine_sequences\nfrom common import load_fashion_mnist, OUTPUTS, plot_image_grid\nimport tensorflow as tf, numpy as np",
  "(X_train, _), (X_test, _) = load_fashion_mnist(train_limit=8000, test_limit=1000, add_channel=True)\nprint(X_train.shape)",
  "conv_ae = build_conv_autoencoder()\nconv_ae.compile(optimizer='nadam', loss='mse')\nconv_ae.summary()",
  "conv_history = conv_ae.fit(X_train, X_train, epochs=3, batch_size=128, validation_split=0.1, verbose=2)",
  "conv_recon = conv_ae.predict(X_test[:10], verbose=0)\nplot_image_grid(X_test[:10], OUTPUTS / 'nb_17_2_conv_inputs.png', 'Inputs')\nplot_image_grid(conv_recon, OUTPUTS / 'nb_17_2_conv_outputs.png', 'Conv AE reconstruction')",
  "sequences = make_sine_sequences(n=2500, timesteps=50, features=2)\nX_seq_train, X_seq_valid = sequences[:2200], sequences[2200:]\nrnn_ae = build_recurrent_autoencoder(timesteps=50, features=2, latent_dim=16)\nrnn_ae.compile(optimizer='nadam', loss='mse')\nrnn_ae.summary()",
  "rnn_history = rnn_ae.fit(X_seq_train, X_seq_train, epochs=3, batch_size=128, validation_data=(X_seq_valid, X_seq_valid), verbose=2)\nseq_recon = rnn_ae.predict(X_seq_valid[:4], verbose=0)\nprint('Recurrent reconstruction shape:', seq_recon.shape)"
 ]},
"lesson_17_3_denoising_sparse.ipynb": {
 "title": "17.3 — Denoising and sparse autoencoders",
 "intro": "Denoising AE corrupts its inputs and learns to reconstruct clean targets. Sparse AE penalizes coding activations, using L1 or KL-divergence sparsity regularization.",
 "cells": [
  "from lessons.lesson_17_3_denoising_sparse import build_denoising_autoencoder, build_sparse_l1_autoencoder, build_sparse_kl_autoencoder\nfrom common import load_fashion_mnist, OUTPUTS, plot_image_grid\nimport numpy as np, tensorflow as tf",
  "(X_train, _), (X_test, _) = load_fashion_mnist(train_limit=10000, test_limit=1000)\nprint(X_train.shape)",
  "denoising_ae = build_denoising_autoencoder(noise_type='dropout', coding_dim=30)\ndenoising_ae.compile(optimizer='nadam', loss='mse')\nden_h = denoising_ae.fit(X_train, X_train, epochs=3, batch_size=128, validation_split=0.1, verbose=2)",
  "rng = np.random.default_rng(42)\nnoisy = np.clip(X_test[:10] + rng.normal(0, 0.25, X_test[:10].shape), 0, 1)\ncleaned = denoising_ae.predict(noisy, verbose=0)\nplot_image_grid(noisy, OUTPUTS / 'nb_17_3_noisy.png', 'Noisy inputs')\nplot_image_grid(cleaned, OUTPUTS / 'nb_17_3_cleaned.png', 'Denoised outputs')",
  "sparse_l1, l1_encoder = build_sparse_l1_autoencoder(coding_dim=300, l1_weight=1e-4)\nsparse_l1.compile(optimizer='nadam', loss='mse')\nl1_h = sparse_l1.fit(X_train, X_train, epochs=3, batch_size=128, validation_split=0.1, verbose=2)",
  "sparse_kl, kl_encoder = build_sparse_kl_autoencoder(coding_dim=300, target_sparsity=0.1, sparsity_weight=5e-3)\nsparse_kl.compile(optimizer='nadam', loss='mse')\nkl_h = sparse_kl.fit(X_train, X_train, epochs=3, batch_size=128, validation_split=0.1, verbose=2)\nactivations = kl_encoder.predict(X_test[:256], verbose=0)\nprint('Fraction of coding activations < 0.05:', float(np.mean(activations < 0.05)))"
 ]},
"lesson_17_4_vae.ipynb": {
 "title": "17.4 — Variational Autoencoders (VAE)",
 "intro": "VAE encoder predicts latent mean μ and log variance γ. Sampling uses the reparameterization trick. The objective combines reconstruction loss and KL latent loss; generation samples z from a standard Gaussian.",
 "cells": [
  "from lessons.lesson_17_4_vae import build_vae\nfrom common import load_fashion_mnist, OUTPUTS, plot_image_grid\nimport tensorflow as tf, numpy as np",
  "(X_train, _), (X_test, _) = load_fashion_mnist(train_limit=12000, test_limit=1000)\nvae, encoder, decoder = build_vae(codings_size=10)\nvae.compile(optimizer='nadam', loss='mse')\nvae.summary()",
  "history = vae.fit(X_train, X_train, epochs=5, batch_size=128, validation_split=0.1, verbose=2)",
  "recon = vae.predict(X_test[:12], verbose=0)\nplot_image_grid(X_test[:12], OUTPUTS / 'nb_17_4_vae_original.png', 'Original')\nplot_image_grid(recon, OUTPUTS / 'nb_17_4_vae_recon.png', 'VAE reconstructions')",
  "z = tf.random.normal([20, 10])\ngenerated = decoder.predict(z, verbose=0)\nplot_image_grid(generated, OUTPUTS / 'nb_17_4_vae_samples.png', 'Generated Fashion-MNIST-like samples', n=20)",
  "# Semantic interpolation along one latent direction\nline = np.zeros((9, 10), dtype=np.float32)\nline[:, 0] = np.linspace(-2, 2, 9)\ninterpolated = decoder.predict(line, verbose=0)\nplot_image_grid(interpolated, OUTPUTS / 'nb_17_4_vae_interpolation.png', 'Latent interpolation', n=9)"
 ]},
"lesson_17_5_gan_dcgan.ipynb": {
 "title": "17.5 — GANs, DCGAN, instability and experience replay",
 "intro": "GAN has a generator and discriminator trained in alternating phases. DCGAN replaces pooling with strided/transpose convolutions, uses BatchNorm in selected layers, ReLU in G, tanh output, and LeakyReLU in D. Training can suffer from mode collapse and oscillation.",
 "cells": [
  "from lessons.lesson_17_5_gan_dcgan import build_dense_gan, build_dcgan, train_gan\nfrom common import load_fashion_mnist, OUTPUTS, plot_image_grid\nimport tensorflow as tf",
  "(X_train, _), _ = load_fashion_mnist(train_limit=8000, test_limit=0, add_channel=True, scale='tanh')\nprint(X_train.shape, X_train.min(), X_train.max())",
  "generator, discriminator = build_dcgan(codings_size=100)\ngenerator.summary(); discriminator.summary()",
  "# Short educational run. Try replay_capacity=300 after the baseline.\ngan, logs = train_gan(generator, discriminator, X_train, codings_size=100, epochs=2, batch_size=32, replay_capacity=0)",
  "samples = generator.predict(tf.random.normal([25, 100]), verbose=0)\nplot_image_grid(samples, OUTPUTS / 'nb_17_5_dcgan_samples.png', 'DCGAN samples', n=25, value_range='tanh')",
  "# Optional: retrain another run with a replay buffer to compare the sample diversity.\n# generator_replay, discriminator_replay = build_dcgan(codings_size=100)\n# gan_replay, replay_logs = train_gan(generator_replay, discriminator_replay, X_train, 100, epochs=2, batch_size=32, replay_capacity=300)"
 ]},
"lesson_17_6_ddpm.ipynb": {
 "title": "17.6 — Denoising Diffusion Probabilistic Model (DDPM)",
 "intro": "Forward diffusion gradually adds isotropic Gaussian noise according to a variance schedule. The model predicts the noise εθ(xₜ,t); reverse sampling repeatedly removes noise. The book uses an improved cosine schedule and notes that generation is slow because many reverse steps are required.",
 "cells": [
  "from lessons.lesson_17_6_ddpm import cosine_variance_schedule, q_sample, build_noise_predictor, prepare_dataset, generate\nfrom common import load_fashion_mnist, OUTPUTS, plot_image_grid\nimport numpy as np, tensorflow as tf, matplotlib.pyplot as plt",
  "T = 100  # small teaching run; book-scale improved schedule uses T=4000\nalpha, alpha_bar, beta = cosine_variance_schedule(T)\nplt.plot(beta); plt.title('Cosine beta schedule'); plt.xlabel('t'); plt.ylabel('beta_t'); plt.show()\nplt.plot(alpha_bar); plt.title('Remaining signal alpha_bar'); plt.xlabel('t'); plt.show()",
  "(X_train, _), (X_test, _) = load_fashion_mnist(train_limit=8000, test_limit=1000)\nx0 = tf.convert_to_tensor(X_test[:8, ..., None] * 2 - 1, dtype=tf.float32)\nnoise = tf.random.normal(tf.shape(x0))\nfor t in [1, 10, 50, T]:\n    xt = q_sample(x0, tf.fill([8], t), noise, alpha_bar)\n    plot_image_grid(((xt.numpy() + 1) / 2).clip(0, 1), OUTPUTS / f'nb_17_6_forward_t{t}.png', f'Forward process t={t}', n=8)",
  "train_ds = prepare_dataset(X_train, alpha_bar, T, batch_size=32, shuffle=True)\nvalid_ds = prepare_dataset(X_test, alpha_bar, T, batch_size=32)\nmodel = build_noise_predictor(T, base_channels=32)\nmodel.compile(optimizer=tf.keras.optimizers.Nadam(learning_rate=1e-3), loss=tf.keras.losses.Huber())\nmodel.summary()",
  "history = model.fit(train_ds, validation_data=valid_ds, epochs=2, verbose=2)",
  "generated = generate(model, T, alpha, alpha_bar, beta, batch_size=16)\nplot_image_grid(generated.numpy(), OUTPUTS / 'nb_17_6_ddpm_generated.png', 'DDPM samples', n=16)"
 ]},
"lesson_17_7_exercises.ipynb": {
 "title": "17.7 — Chapter 17 coding exercises",
 "intro": "End-of-chapter theory exercises 1–9 are answered in EXERCISE_SOLUTIONS.md. This notebook runs the main coding parts: denoising-AE pretraining with only 500 labels (Exercise 10), VAE generation (Exercise 11), and DCGAN/conditional DCGAN (Exercise 12). These are compute-heavy; run one cell at a time.",
 "cells": [
  "from lessons.lesson_17_7_exercises import exercise_10_pretraining, exercise_12_conditional_dcgan\nfrom lessons.lesson_17_4_vae import run as run_vae",
  "# Exercise 10: autoencoder sees unlabeled training images; classifier sees only 500 labels.\n# Start with a subset to test the pipeline.\npretrained_clf, scratch_clf, comparison = exercise_10_pretraining(train_limit=8000, labeled_samples=500, ae_epochs=3, clf_epochs=5)\ncomparison",
  "# Exercise 11: VAE on Fashion-MNIST and sample generated images.\nvae, encoder, decoder = run_vae(train_limit=8000, epochs=3, coding_dim=10)",
  "# Exercise 12: conditional DCGAN. GAN outputs vary significantly across runs.\n# Start small before increasing sample count and epochs.\nconditional_generator, conditional_gan = exercise_12_conditional_dcgan(train_limit=6000, epochs=2, batch_size=32, seed=42)"
 ]}
}

for filename, data in notebooks.items():
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}
    }
    cells = [nbf.v4.new_markdown_cell(f"# {data['title']}\n\n{data['intro']}\n\n**Language:** English concepts + Vietnamese explanations. Run cells in order. Install `requirements.txt` first.")]
    for i, code in enumerate(data["cells"]):
        md = "### Code cell " + str(i+1)
        cells.append(nbf.v4.new_markdown_cell(md))
        cells.append(nbf.v4.new_code_cell(code))
    nb.cells = cells
    path = ROOT / "notebooks" / filename
    nbf.write(nb, path)
print(f"Created {len(notebooks)} notebooks")
