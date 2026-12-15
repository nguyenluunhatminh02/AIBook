# Chapter 9 — Multimodal Large Language Models

A runnable companion package for Chapter 9 of *Hands-On Large Language Models* (Jay Alammar & Maarten Grootendorst). The scope follows the uploaded book: Vision Transformers, CLIP/OpenCLIP, BLIP-2, image preprocessing, image captioning, and multimodal chat / visual question answering.

## Package contents

- 7 Jupyter notebooks, with executed copies in `notebooks/executed/`
- 9 Python scripts (offline and optional pretrained-model inference)
- 4 original toy images and a JSON image manifest
- Offline diagrams and outputs
- Practice exercises and source-scope notes

## Linux quick start

```bash
unzip chapter9_llm_complete.zip
cd chapter9_llm_complete
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_all_offline.py
jupyter lab notebooks
```

## Offline vs pretrained paths

**Offline:** `scripts/01_vit_patch_demo.py` shows image patch extraction and tensor shapes with randomly initialized projection weights; `scripts/03_clip_contrastive_loss.py` demonstrates the symmetric contrastive objective using synthetic paired vectors. These labs teach tensor mechanics, not learned visual semantics.

**Pretrained models:** install the model-specific requirements and run:

```bash
pip install -r requirements-models.txt
python scripts/02_vit_pretrained.py --image data/images/puppy_snow.png
python scripts/04_clip_zero_shot.py
```

OpenCLIP:

```bash
pip install -r requirements-openclip.txt
python scripts/05_openclip_search.py
```

BLIP-2 image captioning / VQA (large checkpoint; high memory and download cost):

```bash
pip install -r requirements-models.txt
python scripts/06_blip2_image_captioning.py --image data/images/supercar_sunset.png
python scripts/07_blip2_visual_question_answering.py --image data/images/supercar_sunset.png --question "What color is the car?"
```

The scripts download pretrained weights from Hugging Face the first time. The package does not include model weights. `Salesforce/blip2-opt-2.7b` is large; use a suitable GPU environment or a smaller compatible BLIP-2 checkpoint if necessary.

## Important interpretation notes

- `scripts/01_vit_patch_demo.py` uses random projection weights only to expose patch/token shapes. It is not a trained ViT.
- `scripts/03_clip_contrastive_loss.py` uses synthetic paired vectors only to demonstrate the contrastive objective. It is not a trained CLIP model.
- Only the optional pretrained scripts perform actual pretrained inference.
- CLIP's softmax scores are normalized across the selected candidate labels and should not be read as calibrated probabilities.
- Image captions and VQA answers can be wrong; inspect the image and verify consequential claims independently.

## Source alignment

See `docs/CHAPTER9_SCOPE.md` for the book-derived topic map and the distinction between core chapter topics and additional implementation labs. The official companion notebook is linked in that file.
