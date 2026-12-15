# Chapter 9 validation report

## Completed in the package build environment

- Python syntax compilation: **9/9** scripts passed.
- Offline ViT patch demo: passed; for a 224×224 image and 16×16 patches it reports 196 patch vectors and a 197-token sequence including CLS. The projection weights are random.
- Offline synthetic CLIP contrastive loss: passed; produces an 8×8 image/text similarity-logit matrix. The paired vectors are synthetic.
- Jupyter notebooks: **7/7** executed and validated with no cell errors.
- ZIP CRC integrity: checked during final packaging.

## Not executed

The build environment does not include `transformers` or `open_clip`; therefore pretrained ViT, CLIP, OpenCLIP, and BLIP-2 inference were not run. The optional pretrained model scripts compile, but actual model loading, GPU memory fit, inference outputs, and accuracy were not validated here. No pretrained performance claims are made.

## Interpretation

The ViT offline demo uses randomly initialized projection and positional parameters, so it only demonstrates image patch and tensor shapes. The CLIP offline demo uses synthetic paired vectors, so it only demonstrates the symmetric contrastive objective. Only the optional scripts call pretrained model checkpoints.
