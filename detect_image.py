from ultralytics import YOLO
import cv2

# Load YOLOv8 model
model = YOLO("yolov8n.pt")  # 'n' = nano (small + fast)

# Run detection on an image
results = model("image.jpg")

# Show result
results.show()
