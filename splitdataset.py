import os
import shutil
import random


DATASET_DIR = "frames"
OUTPUT_DIR = "dataset_split"
train_split = 0.7
val_split = 0.2
test_split = 0.1

# folder output
for split in ["train", "val", "test"]:
    for cls in ["fall", "non-fall"]:
        os.makedirs(os.path.join(OUTPUT_DIR, split, cls), exist_ok=True)


for cls in ["fall", "non-fall"]:
    cls_path = os.path.join(DATASET_DIR, cls)
    files = []

  
    for root, _, filenames in os.walk(cls_path):
        for f in filenames:
            if f.lower().endswith((".jpg", ".png", ".jpeg")):
                files.append(os.path.join(root, f))

    print(f"Class {cls}: {len(files)} samples")

   
    random.shuffle(files)

   
    n_total = len(files)
    n_train = int(train_split * n_total)
    n_val = int(val_split * n_total)
    n_test = n_total - n_train - n_val

    # Split
    train_files = files[:n_train]
    val_files = files[n_train:n_train+n_val]
    test_files = files[n_train+n_val:]

    
    def copy_files(file_list, split):
        for f in file_list:
            dst = os.path.join(OUTPUT_DIR, split, cls, os.path.basename(f))
            shutil.copy(f, dst)

    copy_files(train_files, "train")
    copy_files(val_files, "val")
    copy_files(test_files, "test")

print("Dataset sudah dipisah ke folder:", OUTPUT_DIR)
