import os
from PIL import Image
from tqdm import tqdm

# Paths 
input_dir = "dataset"            
output_dir = "resized_dataset"   
target_size = (300, 300)         # EfficientNetB3 input size

# Output folder
os.makedirs(output_dir, exist_ok=True)

# Resize images
for split in ['valid', 'test']:
    split_input = os.path.join(input_dir, split)
    split_output = os.path.join(output_dir, split)
    os.makedirs(split_output, exist_ok=True)

    for cls in ['train', 'wildfire', 'nowildfire']:
        input_class_dir = os.path.join(split_input, cls)
        output_class_dir = os.path.join(split_output, cls)
        os.makedirs(output_class_dir, exist_ok=True)

        print(f"Resizing {split}/{cls} images...")
        for img_name in tqdm(os.listdir(input_class_dir)):
            input_path = os.path.join(input_class_dir, img_name)
            output_path = os.path.join(output_class_dir, img_name)

            try:
                with Image.open(input_path) as img:
                    img = img.convert("RGB")  # ensure 3 channels
                    img = img.resize(target_size, Image.BILINEAR)
                    img.save(output_path, "JPEG", quality=95)
            except Exception as e:
                print(f"Failed to process {img_name}: {e}")
