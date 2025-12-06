import os
import sys
import json
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools.coco import COCO
from pycocotools import mask as maskUtils

"""
Usage:
  python tools/visualize_coco_annotation.py \
    --coco-root /path/to/coco \
    --image-id 248314 \
    --split val2017 \
    --out outputs/coco_val2017_248314_gt.png

Assumes COCO layout:
  <coco-root>/val2017/*.jpg
  <coco-root>/annotations/instances_val2017.json
"""

import argparse

def load_image(coco_root: str, split: str, file_name: str) -> Image.Image:
    img_path = os.path.join(coco_root, split, file_name)
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")
    return Image.open(img_path).convert("RGB")


def ann_to_mask(ann, height, width):
    segm = ann.get("segmentation")
    if segm is None:
        return None
    if isinstance(segm, list):
        rles = maskUtils.frPyObjects(segm, height, width)
        rle = maskUtils.merge(rles)
    elif isinstance(segm, dict) and "counts" in segm:
        rle = segm
    else:
        return None
    m = maskUtils.decode(rle)
    return m


def visualize(coco: COCO, image_id: int, coco_root: str, split: str, out_path: Optional[str] = None):
    img_info = coco.loadImgs([image_id])[0]
    file_name = img_info["file_name"]
    width, height = img_info["width"], img_info["height"]

    img = load_image(coco_root, split, file_name)
    draw = ImageDraw.Draw(img, "RGBA")

    cat_map = {c["id"]: c["name"] for c in coco.loadCats(coco.getCatIds())}

    ann_ids = coco.getAnnIds(imgIds=[image_id])
    anns = coco.loadAnns(ann_ids)

    # Colors
    rng = np.random.default_rng(42)
    def rand_color(alpha=180):
        c = tuple(rng.integers(0, 256, size=3).tolist() + [alpha])
        return c

    # Draw masks first (semi-transparent), then boxes + labels
    for ann in anns:
        cat_id = ann.get("category_id")
        cat_name = cat_map.get(cat_id, str(cat_id))
        color = rand_color(alpha=90)

        # Mask
        m = ann_to_mask(ann, height, width)
        if m is not None:
            # Create overlay for mask
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            ovr = ImageDraw.Draw(overlay, "RGBA")
            # Draw filled polygons for segmentation if available
            # For RLE mask, fill via per-pixel
            ys, xs = np.where(m > 0)
            for y, x in zip(ys.tolist(), xs.tolist()):
                ovr.point((x, y), fill=color)
            img = Image.alpha_composite(img.convert("RGBA"), overlay)
            draw = ImageDraw.Draw(img, "RGBA")

    # Draw boxes and labels after masks
    for ann in anns:
        cat_id = ann.get("category_id")
        cat_name = cat_map.get(cat_id, str(cat_id))
        bbox = ann.get("bbox")  # [x, y, w, h]
        if bbox is None:
            continue
        x, y, w, h = bbox
        x2, y2 = x + w, y + h
        # Box
        box_color = rand_color(alpha=255)[:3]
        draw.rectangle([(x, y), (x2, y2)], outline=box_color, width=3)
        # Label background
        label = f"{cat_name}"
        tw, th = draw.textlength(label), 12
        draw.rectangle([(x, y - th - 2), (x + tw + 6, y)], fill=(0, 0, 0, 150))
        draw.text((x + 3, y - th - 1), label, fill=(255, 255, 255, 255))

    out_path = out_path or os.path.join(os.getcwd(), f"coco_{split}_{image_id}_gt.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.convert("RGB").save(out_path)
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco-root", required=True, help="Root folder of COCO dataset")
    parser.add_argument("--image-id", type=int, required=True, help="COCO image id (e.g., 248314)")
    parser.add_argument("--split", default="val2017", choices=["train2017", "val2017"], help="Dataset split")
    parser.add_argument("--out", default=None, help="Output file path for visualization")
    args = parser.parse_args()

    ann_file = os.path.join(args.coco_root, "annotations", f"instances_{args.split}.json")
    if not os.path.exists(ann_file):
        raise FileNotFoundError(f"Annotation file not found: {ann_file}")

    coco = COCO(ann_file)
    visualize(coco, args.image_id, args.coco_root, args.split, args.out)

if __name__ == "__main__":
    main()
