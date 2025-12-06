import os
import glob
import re
import subprocess
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", default="outputs", help="Directory containing output images")
    parser.add_argument("--coco-root", required=True, help="Root folder of COCO dataset")
    parser.add_argument("--split", default="val2017", help="Dataset split")
    args = parser.parse_args()

    # Pattern to match image IDs from filenames like:
    # 000000002153_vis_coco.jpg
    # 248314_vis_coco.jpg
    # 21879_vis.jpg
    # We look for leading digits
    
    files = glob.glob(os.path.join(args.outputs_dir, "*.jpg"))
    image_ids = set()

    print(f"Scanning {args.outputs_dir} for images...")
    
    for f in files:
        basename = os.path.basename(f)
        # Skip the grid reports or already generated GTs
        if "report" in basename or "_gt.png" in basename:
            continue
            
        # Try to extract the leading number
        match = re.match(r"^(\d+)", basename)
        if match:
            img_id_str = match.group(1)
            # Convert to int to remove leading zeros, then back to str if needed, 
            # but the visualizer takes int.
            image_ids.add(int(img_id_str))

    print(f"Found {len(image_ids)} unique image IDs: {sorted(list(image_ids))}")

    for img_id in sorted(list(image_ids)):
        print(f"Processing image ID: {img_id}")
        out_name = f"coco_{args.split}_{img_id}_gt.png"
        out_path = os.path.join(args.outputs_dir, out_name)
        
        # Skip if already exists
        if os.path.exists(out_path):
            print(f"  Skipping {out_name}, already exists.")
            continue

        cmd = [
            "python", "tools/visualize_coco_annotation.py",
            "--coco-root", args.coco_root,
            "--image-id", str(img_id),
            "--split", args.split,
            "--out", out_path
        ]
        
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"  Error processing {img_id}: {e}")

if __name__ == "__main__":
    main()
