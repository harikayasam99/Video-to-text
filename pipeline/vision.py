from ultralytics import YOLO

yolo = YOLO("yolov8s.pt")

def detect_objects(image):
    results = yolo(image, verbose=False)
    detections = []

    for r in results:
        for box, cls, conf in zip(
            r.boxes.xyxy,
            r.boxes.cls,
            r.boxes.conf
        ):
            if conf > 0.6:
                detections.append({
                    "class": yolo.names[int(cls)],
                    "bbox": box.tolist(),
                    "conf": float(conf)
                })

    return detections
import open_clip
import torch
from PIL import Image

SEMANTIC_EVENTS = [
    "explaining theory",
    "coding demonstration",
    "slide presentation",
    "diagram explanation",
    "hands-on demo",
]

clip_model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k"
)
tokenizer = open_clip.get_tokenizer("ViT-B-32")

def classify_frame(image_path):
    image = preprocess(Image.open(image_path)).unsqueeze(0)
    text = tokenizer(SEMANTIC_EVENTS)

    with torch.no_grad():
        img_feat = clip_model.encode_image(image)
        txt_feat = clip_model.encode_text(text)
        sim = (img_feat @ txt_feat.T).softmax(dim=-1)

    idx = sim.argmax().item()
    return SEMANTIC_EVENTS[idx], sim[0, idx].item()

