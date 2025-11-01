from ultralytics import YOLO

# Load YOLOv8 pretrained model (Nano version for speed)
model = YOLO('yolov8n.pt')

# Run prediction on sample image
results = model.predict(source='https://ultralytics.com/images/bus.jpg', show=True)

print("✅ Detection completed!")
