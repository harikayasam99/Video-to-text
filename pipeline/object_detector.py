from ultralytics import YOLO
import os

model = YOLO("yolov8n.pt")

def detect_objects(frames_dir):
    objects_per_frame = []

    frame_files = sorted(os.listdir(frames_dir))

    for frame in frame_files:
        frame_path = os.path.join(frames_dir, frame)

        results = model(frame_path, verbose=False)[0]
        names = results.names

        detected = set()
        for cls in results.boxes.cls:
            detected.add(names[int(cls)])

        if detected:
            objects_per_frame.append(", ".join(detected))
        else:
            objects_per_frame.append("no significant objects")

    return objects_per_frame
