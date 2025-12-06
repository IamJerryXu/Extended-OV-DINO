import os
import glob
import random
from PIL import Image, ImageDraw

def create_justified_grid(image_paths, output_path, rows=4, cols=4, target_width=2000, margin=10):
    """
    Creates a grid where images in each row have the same height and the row fills the target_width.
    This results in a 'compact' layout with no wasted space.
    """
    images = []
    for p in image_paths:
        try:
            img = Image.open(p).convert('RGB')
            images.append(img)
        except Exception as e:
            print(f"Error loading {p}: {e}")

    if not images:
        print("No images loaded.")
        return

    # We need exactly rows * cols images. If we have more, slice. If less, adjust rows.
    num_needed = rows * cols
    if len(images) > num_needed:
        images = images[:num_needed]
    
    # Group into rows
    grid_rows = []
    for r in range(rows):
        start_idx = r * cols
        end_idx = start_idx + cols
        row_imgs = images[start_idx:end_idx]
        if not row_imgs:
            break
        grid_rows.append(row_imgs)

    # Process each row
    processed_rows = []
    final_grid_height = 0
    
    # Calculate width available for images (subtracting margins)
    # Margins: (cols - 1) * margin inside + 0 outside (or we can add border)
    # Let's assume margin is only between images.
    available_width = target_width - (cols - 1) * margin

    for row_imgs in grid_rows:
        # Calculate aspect ratios
        ratios = [img.width / img.height for img in row_imgs]
        total_ratio = sum(ratios)
        
        # Calculate the common height for this row to fill target_width
        # W = sum(h * r_i) + margins
        # W - margins = h * sum(r_i)
        # h = (W - margins) / sum(r_i)
        
        row_height = int(available_width / total_ratio)
        
        # Resize images
        resized_imgs = []
        current_row_width = 0
        for img in row_imgs:
            new_w = int(img.width * (row_height / img.height))
            # Resize using LANCZOS for quality
            img_resized = img.resize((new_w, row_height), Image.Resampling.LANCZOS)
            resized_imgs.append(img_resized)
            current_row_width += new_w
        
        # Adjust last image to fix rounding errors to match target_width exactly
        # The total width of images + margins should be target_width
        # current total width = sum(new_w) + (len(row)-1)*margin
        # We might be off by a few pixels.
        
        processed_rows.append(resized_imgs)
        final_grid_height += row_height
    
    # Add vertical margins to total height
    final_grid_height += (len(processed_rows) - 1) * margin
    
    # Create canvas
    canvas = Image.new("RGB", (target_width, final_grid_height), (255, 255, 255))
    
    y_offset = 0
    for row_imgs in processed_rows:
        x_offset = 0
        # Recalculate row height from first image (they are all same height in a row)
        if not row_imgs: continue
        row_h = row_imgs[0].height
        
        for i, img in enumerate(row_imgs):
            canvas.paste(img, (x_offset, y_offset))
            x_offset += img.width + margin
            
        y_offset += row_h + margin

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    canvas.save(output_path, quality=95)
    print(f"Saved compact grid visualization to {output_path}")

def find_pred_image(outputs_dir, img_id):
    # Try various naming patterns found in the directory
    patterns = [
        f"{img_id}_vis_coco.jpg",
        f"{img_id:012d}_vis_coco.jpg",
        f"{img_id}_vis.jpg",
        f"{img_id:012d}_vis.jpg"
    ]
    for p in patterns:
        path = os.path.join(outputs_dir, p)
        if os.path.exists(path):
            return path
    return None

def main():
    outputs_dir = "outputs"
    gt_output_file = os.path.join(outputs_dir, "gt_grid_4x4_compact.jpg")
    pred_output_file = os.path.join(outputs_dir, "pred_grid_4x4_compact.jpg")
    
    # Find all generated GT images
    pattern = os.path.join(outputs_dir, "coco_val2017_*_gt.png")
    gt_files = glob.glob(pattern)
    
    if not gt_files:
        print("No GT images found matching pattern:", pattern)
        return

    # Pair GT images with Prediction images
    pairs = []
    for gt_path in gt_files:
        # Extract ID from filename: coco_val2017_{id}_gt.png
        basename = os.path.basename(gt_path)
        try:
            # basename is like coco_val2017_248314_gt.png
            parts = basename.split('_')
            # parts: ['coco', 'val2017', '248314', 'gt.png']
            img_id = int(parts[2])
            
            pred_path = find_pred_image(outputs_dir, img_id)
            if pred_path:
                pairs.append((gt_path, pred_path))
        except Exception as e:
            print(f"Skipping {basename}: {e}")
            continue

    print(f"Found {len(pairs)} pairs of (GT, Pred) images.")
    
    # Select 16 random pairs
    num_images = 16
    if len(pairs) < num_images:
        print(f"Warning: Only found {len(pairs)} pairs, using all of them.")
        selected_pairs = pairs
    else:
        # Shuffle and pick
        random.seed(42) 
        selected_pairs = random.sample(pairs, num_images)
        
    print(f"Selected {len(selected_pairs)} pairs for the grids.")
    
    # Unzip pairs
    gt_images = [p[0] for p in selected_pairs]
    pred_images = [p[1] for p in selected_pairs]
    
    # Generate GT Grid
    print("Generating GT Grid...")
    create_justified_grid(gt_images, gt_output_file, rows=4, cols=4, target_width=2400, margin=20)
    
    # Generate Pred Grid (using same order)
    print("Generating Prediction Grid...")
    create_justified_grid(pred_images, pred_output_file, rows=4, cols=4, target_width=2400, margin=20)

if __name__ == "__main__":
    main()
