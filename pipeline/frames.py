import os
from ultralytics import YOLO
from pipeline.captioner import generate_caption

yolo = YOLO("yolov8s.pt")

def load_objects_and_captions(frames_dir):
    objects = []
    captions = []

    for img in sorted(os.listdir(frames_dir)):
        img_path = os.path.join(frames_dir, img)

        # YOLO
        results = yolo(img_path, verbose=False)
        for r in results:
            for c in r.boxes.cls:
                objects.append(yolo.names[int(c)])

        # BLIP
        captions.append(generate_caption(img_path))

    return objects, captions
