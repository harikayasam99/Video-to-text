import os
import json
import random
import shutil
from tqdm import tqdm

from pipeline.frames import extract_frames
from pipeline.audio import transcribe
from pipeline.vision import detect_objects, classify_frame
from pipeline.caption import generate_caption

# ---------------- CONFIG ---------------- #

RAW_VIDEO_DIR = "data/raw_videos"
FRAME_DIR = "data/frames"

YOLO_DATASET = "datasets/yolo"
CLIP_DATASET = "datasets/clip"
BLIP_DATASET = "datasets/blip"

TRAIN_SPLIT = 0.8

YOLO_CONF_THRESH = 0.6
CLIP_CONF_THRESH = 0.3

os.makedirs(YOLO_DATASET, exist_ok=True)
os.makedirs(CLIP_DATASET, exist_ok=True)
os.makedirs(BLIP_DATASET, exist_ok=True)

# ---------------- HELPERS ---------------- #

def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def train_val_split(items, split=0.8):
    random.shuffle(items)
    cut = int(len(items) * split)
    return items[:cut], items[cut:]


# ---------------- MAIN PIPELINE ---------------- #

def process_video(video_path):
    video_id = os.path.splitext(os.path.basename(video_path))[0]
    frame_out = os.path.join(FRAME_DIR, video_id)

    print(f"\n🎥 Processing video: {video_id}")

    # 1️⃣ Extract frames
    extract_frames(video_path, frame_out, fps=1)

    # 2️⃣ Transcribe audio
    transcript = transcribe(video_path)

    # Save transcript
    save_json(f"{frame_out}/transcript.json", transcript)

    yolo_samples = []
    clip_samples = []
    blip_samples = []

    frames = sorted(
        [f for f in os.listdir(frame_out) if f.endswith(".jpg")]
    )

    for frame_name in tqdm(frames, desc="Processing frames"):
        frame_path = os.path.join(frame_out, frame_name)

        # 3️⃣ YOLO auto-label
        detections = detect_objects(frame_path)
        strong_dets = [d for d in detections if d["conf"] >= YOLO_CONF_THRESH]

        if strong_dets:
            yolo_samples.append({
                "image": frame_path,
                "detections": strong_dets
            })

        # 4️⃣ CLIP semantic label
        label, score = classify_frame(frame_path)
        if score >= CLIP_CONF_THRESH:
            clip_samples.append({
                "image": frame_path,
                "label": label,
                "confidence": score
            })

        # 5️⃣ BLIP caption
        caption = generate_caption(frame_path)
        if len(caption.split()) >= 6:
            blip_samples.append({
                "image": frame_path,
                "caption": caption
            })

    return yolo_samples, clip_samples, blip_samples


# ---------------- DATASET SAVE ---------------- #

def build_dataset():
    all_yolo, all_clip, all_blip = [], [], []

    videos = [
        os.path.join(RAW_VIDEO_DIR, v)
        for v in os.listdir(RAW_VIDEO_DIR)
        if v.endswith(".mp4")
    ]

    for video in videos:
        yolo_s, clip_s, blip_s = process_video(video)
        all_yolo.extend(yolo_s)
        all_clip.extend(clip_s)
        all_blip.extend(blip_s)

    print("\n📊 Dataset sizes:")
    print(f"YOLO samples: {len(all_yolo)}")
    print(f"CLIP samples: {len(all_clip)}")
    print(f"BLIP samples: {len(all_blip)}")

    # ---------------- SPLITS ---------------- #

    yolo_train, yolo_val = train_val_split(all_yolo, TRAIN_SPLIT)
    clip_train, clip_val = train_val_split(all_clip, TRAIN_SPLIT)
    blip_train, blip_val = train_val_split(all_blip, TRAIN_SPLIT)

    save_json(f"{YOLO_DATASET}/train.json", yolo_train)
    save_json(f"{YOLO_DATASET}/val.json", yolo_val)

    save_json(f"{CLIP_DATASET}/train.json", clip_train)
    save_json(f"{CLIP_DATASET}/val.json", clip_val)

    save_json(f"{BLIP_DATASET}/train.json", blip_train)
    save_json(f"{BLIP_DATASET}/val.json", blip_val)

    print("\n✅ Datasets built successfully!")


# ---------------- ENTRY ---------------- #

if __name__ == "__main__":
    build_dataset()
