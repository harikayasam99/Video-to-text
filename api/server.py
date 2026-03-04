from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
import shutil, os, json
from pathlib import Path

from pipeline.frame_extractor import extract_frames
from pipeline.frames import load_objects_and_captions
from pipeline.summarizer import summarize_video
from pipeline.translator import translate

app = FastAPI(title="Video to Text Summarization")

app.mount("/ui", StaticFiles(directory="ui", html=True), name="ui")

UPLOAD_DIR = "data/raw_videos"
FRAME_DIR = "data/frames"
RESULTS_FILE = Path("evaluation/results.json")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(FRAME_DIR, exist_ok=True)
RESULTS_FILE.parent.mkdir(exist_ok=True)


def save_result(video_name, summary):
    data = json.loads(RESULTS_FILE.read_text()) if RESULTS_FILE.exists() else {}
    data[video_name] = summary
    RESULTS_FILE.write_text(json.dumps(data, indent=2))


@app.post("/summarize")
async def summarize(video: UploadFile = File(...), lang: str = "en"):
    video_path = os.path.join(UPLOAD_DIR, video.filename)

    with open(video_path, "wb") as f:
        shutil.copyfileobj(video.file, f)

    frames_dir = extract_frames(video_path, FRAME_DIR)
    objects, captions = load_objects_and_captions(frames_dir)

    summary_en = summarize_video(objects, captions)
    summary_out = translate(summary_en, lang) if lang != "en" else summary_en

    save_result(video.filename, summary_en)

    return {
        "summary_en": summary_en,
        "summary": summary_out,
        "language": lang
    }
