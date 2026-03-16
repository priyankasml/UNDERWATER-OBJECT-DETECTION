from ultralytics import YOLO

# Load last checkpoint
model = YOLO("runs/detect/train7/weights/last.pt")

model.train(
    data="dataset.yaml",
    epochs=30,   # total epochs you want
    imgsz=640,
    batch=8,
    resume=True
)