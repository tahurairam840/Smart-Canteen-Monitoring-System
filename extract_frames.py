
import cv2
import os

video_path = "data/store_video.mp4"
output_folder = "data/frames"

os.makedirs(output_folder, exist_ok=True)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video")
    exit()

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("Total frames:", total_frames)

# Extract 12 frames evenly throughout the video
number_of_frames = 12

frame_positions = [
    int(i * (total_frames - 1) / (number_of_frames - 1))
    for i in range(number_of_frames)
]

for i, position in enumerate(frame_positions):

    cap.set(cv2.CAP_PROP_POS_FRAMES, position)
    ret, frame = cap.read()

    if ret:
        filename = os.path.join(
            output_folder,
            f"frame_{i+1}.jpg"
        )

        cv2.imwrite(filename, frame)
        print("Saved:", filename)

cap.release()

print("Frame extraction completed!")
