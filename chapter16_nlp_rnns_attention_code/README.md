# Chapter 16 — Natural Language Processing with RNNs and Attention

This package contains independent, runnable teaching labs aligned with Chapter 16 of *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow, 3rd Edition*. The source chapter moves from character-level RNN language modeling to sentiment analysis, English–Spanish sequence-to-sequence translation, attention, the Transformer, pretrained language models, Hugging Face, and a survey of vision/multimodal Transformers.

> These are original educational implementations aligned with the chapter, not a verbatim copy of the book's notebook. Some items at the end of the chapter are brief research overviews; the ViT and CLIP labs are practical companion implementations rather than claims that the book provides a full training recipe for those models.

## Lab map

| File | Topic | Main ideas |
|---|---|---|
| `00_character_tokenization_and_windows.py` | Character tokenization | `TextVectorization(split="character")`, next-character windows |
| `01_char_rnn_stateless.py` | Stateless Char-RNN | GRU language model, temperature and top-k sampling |
| `02_char_rnn_stateful.py` | Stateful Char-RNN | Non-overlapping windows, preserved state, reset callback |
| `03_imdb_sentiment_gru_masking.py` | Sentiment analysis | IMDb, `TextVectorization`, Embedding, `mask_zero=True`, GRU |
| `04_imdb_sentiment_hf_pipeline.py` | Pretrained sentiment | Hugging Face pipeline |
| `05_rnn_encoder_decoder_translation.py` | NMT with RNN | English–Spanish, encoder/decoder, teacher forcing |
| `06_rnn_attention_translation.py` | NMT with attention | BiLSTM encoder, Luong-style attention |
| `07_attention_mechanisms_numpy.py` | Attention math | Query/key/value, scaled dot-product attention |
| `08_transformer_components_and_positional_encoding.py` | Transformer blocks | Sinusoidal positions, multi-head attention |
| `09_transformer_translation_en_es.py` | Transformer NMT | Encoder, causal decoder mask, cross-attention, training |
| `10_beam_search_decoder.py` | Beam search | Keep top-k partial hypotheses while decoding |
| `11_mini_gpt_causal_language_model.py` | GPT-style model | Decoder-only causal self-attention and next-token prediction |
| `12_bert_mlm_fill_mask.py` | BERT/MLM | Pretrained fill-mask pipeline |
| `13_huggingface_transformers_pipeline.py` | Hugging Face API | `pipeline`, tokenizer, pretrained model loading |
| `14_finetune_distilbert_imdb.py` | Fine-tuning | DistilBERT + IMDb + `Trainer` (PyTorch backend) |
| `15_vision_transformer_fashion_mnist.py` | ViT companion lab | Image patches, position embeddings, encoder blocks |
| `16_clip_image_text_search.py` | CLIP companion lab | Joint image/text embeddings, text-to-image ranking |
| `17_sequence_classification_with_attention.py` | Attention classifier | Self-attention and mask-aware pooling |

`common.py` contains shared helpers to download the Shakespeare corpus and the English–Spanish sentence-pair data.

## Environment

Recommended: Python 3.10–3.12. TensorFlow training labs need TensorFlow 2.x. Hugging Face labs use PyTorch and the `transformers` library. Some optional Hugging Face labs download pretrained checkpoints (which can be large) and need an Internet connection on first run.

### Setup (Linux)

```bash
unzip chapter16_nlp_rnns_attention_code.zip
cd chapter16_nlp_rnns_attention
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you prefer a smaller installation, install only the dependencies for the labs you want:

```bash
pip install numpy matplotlib
pip install "tensorflow>=2.15,<2.19" tensorflow-datasets
pip install torch transformers datasets evaluate accelerate pillow
```

## Start with labs that do not require model downloads

```bash
python 07_attention_mechanisms_numpy.py
python 10_beam_search_decoder.py
```

## TensorFlow labs

```bash
python 00_character_tokenization_and_windows.py --show 2
python 01_char_rnn_stateless.py --epochs 3 --limit-chars 200000
python 02_char_rnn_stateful.py --epochs 2 --limit-chars 150000
python 03_imdb_sentiment_gru_masking.py --epochs 2 --limit-train 5000
python 05_rnn_encoder_decoder_translation.py --epochs 3 --limit-pairs 10000
python 06_rnn_attention_translation.py --epochs 3 --limit-pairs 8000
python 08_transformer_components_and_positional_encoding.py
python 09_transformer_translation_en_es.py --epochs 3 --limit-pairs 10000
python 11_mini_gpt_causal_language_model.py --epochs 2 --limit-chars 150000
python 15_vision_transformer_fashion_mnist.py --epochs 3
python 17_sequence_classification_with_attention.py --epochs 3
```

The first run of the Char-RNN downloads Shakespeare text. NMT labs download the `spa-eng` corpus. The IMDb lab downloads IMDb through TensorFlow Datasets. These downloads are saved in local caches.

## Hugging Face / PyTorch labs

```bash
python 04_imdb_sentiment_hf_pipeline.py
python 12_bert_mlm_fill_mask.py
python 13_huggingface_transformers_pipeline.py --task sentiment
python 14_finetune_distilbert_imdb.py --limit 2000 --epochs 1
```

For CLIP, provide local image files:

```bash
python 16_clip_image_text_search.py ./images/photo1.jpg ./images/photo2.jpg \
  --prompts "a photo of a cat" "a photo of a dog" "a landscape photograph"
```

## Important implementation notes

1. **Stateless vs stateful RNN:** stateless training shuffles overlapping windows. Stateful training preserves hidden state between batches, so each batch must continue the corresponding stream; this package uses batch size 1 for a simple, correct demonstration.
2. **Sentiment masking:** variable-length reviews are padded. `Embedding(mask_zero=True)` ensures the recurrent layer ignores padding rather than letting many zeros wash out the content.
3. **Teacher forcing:** the decoder receives target tokens shifted by one position during training; at inference it must consume its own previous prediction.
4. **Attention masks:** encoder padding masks, decoder padding masks, and causal masks serve different purposes. The Transformer lab keeps the decoder from attending to future target tokens.
5. **Hugging Face model versions:** model IDs and framework integration evolve. Some newer models may no longer provide TensorFlow weights; the fine-tuning lab intentionally uses the PyTorch `Trainer` API. Check a model card before downloading.
6. **ViT and CLIP:** they appear in the chapter's broader survey/exercises. The ViT lab trains a small model on Fashion-MNIST; the CLIP lab uses pretrained embeddings for zero-shot image/text matching.
7. **Compute:** start with small `--limit` values and a few epochs. Full translation, large language-model checkpoints, and ViT training can use substantial RAM/VRAM and disk space.

## Expected outputs

Models and generated text are written under `outputs/`. The folder is created automatically. Do not commit downloaded datasets or large model checkpoints unless you intend to version them.
