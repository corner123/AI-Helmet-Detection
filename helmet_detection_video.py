import cv2
import math
import cvzone
from ultralytics import YOLO
import os

# Initialize video capture
video_path = "Media/bike_1.mp4"
cap = cv2.VideoCapture(video_path)

# Get video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"视频信息：{width}x{height} @ {fps}fps, 共 {total_frames} 帧")

# Setup video writer to save output
output_path = "results/output_video.avi"
os.makedirs("results", exist_ok=True)
# 使用 XVID 编码器，兼容性更好
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

print(f"结果将保存到：{output_path}")

# Load YOLO model with custom weights
model = YOLO("Weights/best.pt")

# Define class names
classNames = ['With Helmet', 'Without Helmet']

frame_count = 0

while True:
    success, img = cap.read()
    if not success:
        break  # Break the loop if the video has ended

    # --- THIS IS THE CRITICAL CHANGE ---
    # Change from model() to model.track()
    # 'persist=True' tells the tracker to remember IDs between frames
    results = model.track(img, persist=True, conf=0.4)
    # --- END OF CHANGE ---

    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            w, h = x2 - x1, y2 - y1
            cvzone.cornerRect(img, (x1, y1, w, h))

            conf = math.ceil((box.conf[0] * 100)) / 100
            cls = int(box.cls[0])

            # --- NEW PART: GET TRACKER ID ---
            # Default to 0 if no ID is found
            track_id = 0
            if box.id is not None:
                track_id = int(box.id[0])
            # --- END OF NEW PART ---

            # Display text, now with the ID
            cvzone.putTextRect(img, f'ID: {track_id} {classNames[cls]} {conf}', (max(0, x1), max(35, y1)), scale=1, thickness=1)

    # Write the frame to output video
    out.write(img)

    frame_count += 1
    progress = (frame_count / total_frames) * 100
    print(f"处理进度：{progress:.1f}% ({frame_count}/{total_frames})", end='\r')

# Release resources
cap.release()
out.release()  # Save the output video
cv2.destroyAllWindows()

print(f"\n完成！视频已保存到：{output_path}")