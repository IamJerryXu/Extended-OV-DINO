#!/usr/bin/env bash
set -euo pipefail

# Runs demo.sh on 25 random val2017 images and stitches the results into a 5x5 grid.

script_dir="$(cd "$(dirname "$0")" && pwd)"
root_dir="$(realpath "$script_dir/../..")"
code_dir="$root_dir/ovdino"
val_dir="$root_dir/datas/lvis/val2017"
output_dir="$code_dir/outputs"

num_images=25
grid_cols=5
grid_rows=5

config_file="$code_dir/projects/ovdino/configs/ovdino_swin_tiny224_bert_base_infer_demo.py"
weights_file="$root_dir/inits/ovdino/ovdino_swint_ogc-coco50.2_lvismv40.0_lvis32.9.pth"
category_names="person bicycle car motorcycle airplane bus train truck boat traffic light fire hydrant stop sign parking meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard sports ball kite baseball bat baseball glove skateboard surfboard tennis racket bottle wine glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot dog pizza donut cake chair couch potted plant bed dining table toilet tv laptop mouse remote keyboard cell phone microwave oven toaster sink refrigerator book clock vase scissors teddy bear hair drier toothbrush"

if [ ! -d "$val_dir" ]; then
  echo "Missing validation directory: $val_dir" >&2
  exit 1
fi

mkdir -p "$output_dir"

mapfile -t samples < <(find "$val_dir" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | shuf | head -n "$num_images")

if [ "${#samples[@]}" -lt "$num_images" ]; then
  echo "Found only ${#samples[@]} images in $val_dir (need $num_images)" >&2
  exit 1
fi

echo "Running demo on ${#samples[@]} random samples from $val_dir"
outputs=()
for img in "${samples[@]}"; do
  base="$(basename "$img")"
  stem="${base%.*}"
  out_file="$output_dir/${stem}_vis_coco.jpg"
  outputs+=("$out_file")
  echo "-> $base"
  bash "$script_dir/demo.sh" "$config_file" "$weights_file" "$category_names" "$img" "$out_file"
done

grid_output="$output_dir/val2017_grid_$(date +%Y%m%d_%H%M%S).jpg"
python - "$grid_output" "$grid_cols" "$grid_rows" "${outputs[@]}" <<'PY'
import sys
from pathlib import Path

from PIL import Image

grid_path = Path(sys.argv[1])
cols = int(sys.argv[2])
rows = int(sys.argv[3])
paths = [Path(p) for p in sys.argv[4:]]

images = [Image.open(p).convert("RGB") for p in paths]
min_w = min(im.width for im in images)
min_h = min(im.height for im in images)
images = [im.resize((min_w, min_h), Image.LANCZOS) for im in images]

grid = Image.new("RGB", (min_w * cols, min_h * rows), color="white")
for idx, im in enumerate(images):
    r = idx // cols
    c = idx % cols
    grid.paste(im, (c * min_w, r * min_h))

grid.save(grid_path)
print(f"Saved grid to {grid_path}")
PY

echo "Grid written to $grid_output"
