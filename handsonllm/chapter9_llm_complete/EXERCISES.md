# Chapter 9 — Practice exercises

1. Change ViT patch size from 16 to 32. Calculate the patch sequence length for a 224×224 image and include the class token.
2. Explain the roles of the image encoder, text encoder, and shared embedding space in CLIP.
3. Implement the symmetric contrastive loss and explain why it contains both image-to-text and text-to-image cross-entropy terms.
4. Use a pretrained CLIP model to zero-shot classify the four sample images. Add two plausible distractor labels and record how candidate-set changes affect softmax scores.
5. Use CLIP to retrieve the most relevant image for a text query. Then reverse the task: retrieve the closest caption for an image.
6. Compare ViT classification and CLIP zero-shot classification. What labels are they able to predict, and what training objectives shape those behaviors?
7. Draw the BLIP-2 data path and explain the role of the Q-Former.
8. Run BLIP-2 image captioning on three images. Inspect errors, missing details, and overconfident statements.
9. Run visual question answering with at least five questions per image. Distinguish facts visible in the image from unsupported guesses.
10. Propose an evaluation protocol for a multimodal search system: dataset splits, Recall@K, negative examples, and human review.

## Short answer guide

- 224/16 = 14 patches per side, 14×14 = 196 patches; including CLS gives 197 tokens.
- CLIP learns matching image/text representations with a contrastive objective over a batch.
- BLIP-2's Q-Former bridges a frozen/pretrained vision encoder and a pretrained LLM; the core architecture avoids training both large components from scratch.
- VQA processes image and question together; captioning generates a general description from an image.
