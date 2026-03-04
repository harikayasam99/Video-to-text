from ultralytics import YOLO

def train():
    model = YOLO("yolov8s.pt")  # good balance

    model.train(
        data="datasets/yolo/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        project="models/yolo",
        name="video_domain_yolo",
        pretrained=True
    )

if __name__ == "__main__":
    train()
