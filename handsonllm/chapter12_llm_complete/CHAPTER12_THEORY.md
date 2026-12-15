# Chapter 12 — Core equations and mental models

## Three training stages

- **Pretraining / language modeling:** predict the next token over broad text.
- **Supervised fine-tuning (SFT):** predict assistant response tokens conditioned on instructions/conversation context.
- **Preference tuning:** optimize the model toward preferred responses using comparison data.

## Assistant-only loss masking

In instruction tuning, a chat is serialized into tokens. The training loss is often applied to the assistant response tokens, while user/system prompt tokens are masked from the target loss. In Hugging Face causal-LM labels, `-100` is the conventional ignore index. The offline lab uses a tiny whitespace tokenizer only to show the alignment concept.

## LoRA

For a frozen projection matrix \(W\), LoRA learns a low-rank update:

\[
W' = W + \frac{\alpha}{r}BA,
\]

where \(A\in\mathbb{R}^{r\times d_{in}}\), \(B\in\mathbb{R}^{d_{out}\times r}\), and rank \(r\) is much smaller than the original dimensions. Trainable parameters for this projection are \(r(d_{in}+d_{out})\), rather than \(d_{in}d_{out}\).

## QLoRA

QLoRA combines a quantized frozen base model (the chapter uses 4-bit NF4 with double quantization) and trainable LoRA adapters. A raw weight-storage estimate is not a training VRAM estimate: activations, adapter gradients, optimizer states, temporary buffers, and runtime overhead also consume memory.

## Pairwise reward model

Given prompt \(x\), chosen completion \(y_w\), and rejected completion \(y_l\), a reward model outputs \(r(x,y)\). A common pairwise objective is:

\[
\mathcal{L}_{RM}=-\log\sigma(r(x,y_w)-r(x,y_l)).
\]

## DPO

With policy \(\pi_\theta\), frozen reference \(\pi_{ref}\), and preference pair \((y_w,y_l)\), define:

\[
z=\beta\left[\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)}-\log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right],
\]

\[
\mathcal{L}_{DPO}=-\log\sigma(z).
\]

The DPO offline demo optimizes this scalar relationship using synthetic log probabilities; it is not a language-model DPO run.

## Evaluation

The chapter notes that no single generative-model metric is sufficient. Word-level metrics such as perplexity, ROUGE, BLEU, and BERTScore, public benchmarks, and human evaluation each capture different aspects. Human review should consider correctness, relevance, clarity, instruction following, and safety.
