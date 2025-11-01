from ultralytics import YOLO
import cv2
from collections import Counter

# Load YOLOv8 model
model = YOLO('yolov8n.pt')

# Load your video
video_path = 'test_drive.mp4'
cap = cv2.VideoCapture(video_path)

# Object counter
object_counter = Counter()

frame_count = 0

print("🔍 Analyzing video... please wait...")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame_count += 1

    # Run YOLOv8 detection on the frame
    results = model(frame, verbose=False)

    # Extract detected class names
    for r in results:
        names = r.names
        for cls in r.boxes.cls:
            class_name = names[int(cls)]
            object_counter[class_name] += 1

cap.release()

# Print summary
print("\n📊 Video Analysis Completed!")
print(f"Total frames processed: {frame_count}")
print("\nObject summary:")
for obj, count in object_counter.items():
    print(f" - {obj.capitalize()}: {count}")
