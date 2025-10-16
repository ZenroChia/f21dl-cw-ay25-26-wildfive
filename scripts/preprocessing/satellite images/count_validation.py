import os

# Root folder of your resized dataset
DATASET_DIR = "resized_dataset"

# Allowed image extensions
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def count_images_in_folder(folder_path):
    """Count all valid image files in a folder (non-recursive)."""
    count = 0
    for file in os.listdir(folder_path):
        ext = os.path.splitext(file)[1].lower()
        if ext in ALLOWED_EXTS:
            count += 1
    return count

def main():
    print(f"Counting images in '{DATASET_DIR}'...\n")
    total = 0

    # Go through train/valid/test
    for split in ["train", "valid", "test"]:
        split_path = os.path.join(DATASET_DIR, split)
        if not os.path.exists(split_path):
            print(f"⚠️  Split folder missing: {split_path}")
            continue

        print(f"=== {split.upper()} SPLIT ===")
        split_total = 0
        for label_folder in os.listdir(split_path):
            class_path = os.path.join(split_path, label_folder)
            if not os.path.isdir(class_path):
                continue

            num_images = count_images_in_folder(class_path)
            print(f"{label_folder:<15}: {num_images}")
            split_total += num_images
            total += num_images

        print(f"Total in {split}: {split_total}\n")

    print(f"📊 Grand Total (all splits): {total}")

if __name__ == "__main__":
    main()
