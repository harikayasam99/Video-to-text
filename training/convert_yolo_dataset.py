import os
import json
import cv2

CLASSES = [
    "person",
    "laptop",
    "whiteboard",
    "projector",
    "slide",
    "mobile_phone",
    "code_editor",
    "diagram",
    "terminal",
]

SRC_JSON = "datasets/yolo/train.json"
OUT_DIR = "datasets/yolo/images"
LABEL_DIR = "datasets/yolo/labels"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LABEL_DIR, exist_ok=True)

with open(SRC_JSON) as f:
    data = json.load(f)

for item in data:
    img_path = item["image"]
    img_name = os.path.basename(img_path)

    img = cv2.imread(img_path)
    h, w, _ = img.shape

    label_lines = []

    for det in item["detections"]:
        if det["class"] not in CLASSES:
            continue

        cls_id = CLASSES.index(det["class"])
        x1, y1, x2, y2 = det["bbox"]

        x_center = ((x1 + x2) / 2) / w
        y_center = ((y1 + y2) / 2) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h

        label_lines.append(
            f"{cls_id} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}"
        )

    if label_lines:
        cv2.imwrite(f"{OUT_DIR}/{img_name}", img)
        with open(f"{LABEL_DIR}/{img_name.replace('.jpg', '.txt')}", "w") as f:
            f.write("\n".join(label_lines))
