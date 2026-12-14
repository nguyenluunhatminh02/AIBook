"""CLIP zero-shot image/text matching and a small natural-language image search."""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+", help="Local image file paths")
    p.add_argument("--prompts", nargs="+", default=["a photo of a cat", "a photo of a dog", "a landscape photograph"])
    p.add_argument("--model", default="openai/clip-vit-base-patch32")
    args = p.parse_args()
    try:
        import torch
        from PIL import Image
        from transformers import CLIPProcessor, CLIPModel
    except ImportError as exc:
        raise SystemExit("Install optional dependencies: pip install transformers torch pillow") from exc
    paths = [Path(x) for x in args.images]
    for path in paths:
        if not path.exists(): raise FileNotFoundError(path)
    images = [Image.open(path).convert("RGB") for path in paths]
    processor = CLIPProcessor.from_pretrained(args.model)
    model = CLIPModel.from_pretrained(args.model)
    inputs = processor(text=args.prompts, images=images, return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)
    for image_path, row in zip(paths, probs):
        order = torch.argsort(row, descending=True)
        print(f"\n{image_path}:")
        for index in order.tolist():
            print(f"  {row[index].item():.4f}  {args.prompts[index]}")


if __name__ == "__main__":
    main()
