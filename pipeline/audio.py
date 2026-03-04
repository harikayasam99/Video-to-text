import whisper
import moviepy.editor as mp
import os

def transcribe(video_path, model_name="medium"):
    model = whisper.load_model(model_name)
    video = mp.VideoFileClip(video_path)

    # 🔴 IMPORTANT FIX
    if video.audio is None:
        print("⚠️ No audio track found. Skipping transcription.")
        return []

    audio_path = video_path.replace(".mp4", ".wav")
    video.audio.write_audiofile(audio_path, logger=None)

    result = model.transcribe(audio_path)
    os.remove(audio_path)

    return result["segments"]
