import os
import cv2

dataset_dirs = [
    "data/fall-20250901T051701Z-1-001/fall",
    "data/non-fall-20250901T051511Z-1-001/non-fall"
]

categories = ["fall", "non-fall"]
output_dir = "frames"

for dataset_dir, category in zip(dataset_dirs, categories):
    for subject in os.listdir(dataset_dir):
        subject_path = os.path.join(dataset_dir, subject)
        if not os.path.isdir(subject_path):
            continue

        for file in os.listdir(subject_path):
            if file.endswith(".mp4"):
                video_path = os.path.join(subject_path, file)
                print(f"Proses {category}: {video_path}")

                cap = cv2.VideoCapture(video_path)
                count = 0
                video_name = os.path.splitext(os.path.basename(video_path))[0]
                save_path = os.path.join(output_dir, category, video_name)
                os.makedirs(save_path, exist_ok=True)

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_name = f"{count:05d}.jpg"
                    cv2.imwrite(os.path.join(save_path, frame_name), frame)
                    count += 1

                cap.release()

print("Ekstraksi selesai.")
