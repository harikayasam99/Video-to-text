import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from pipeline.frames import extract_frames, embed_frames
from pipeline.audio import transcribe


def segment_scenes(
    frame_embeddings,
    timestamps,
    threshold=0.85
):
    """
    Groups frames into scenes based on visual similarity.
    """
    scenes = []
    start_idx = 0

    for i in range(1, len(frame_embeddings)):
        sim = cosine_similarity(
            frame_embeddings[i - 1].reshape(1, -1),
            frame_embeddings[i].reshape(1, -1)
        )[0][0]

        if sim < threshold:
            scenes.append((start_idx, i))
            start_idx = i

    scenes.append((start_idx, len(frame_embeddings)))
    return scenes


def get_scenes(video_path, fps=1):
    """
    Main scene extraction pipeline.
    Returns structured scene metadata.
    """

    # 1️⃣ Extract frames
    frames, timestamps = extract_frames(video_path, fps=fps)

    if len(frames) == 0:
        return []

    # 2️⃣ Embed frames using CLIP
    frame_embeddings = embed_frames(frames)

    # 3️⃣ Segment scenes
    scene_ranges = segment_scenes(frame_embeddings, timestamps)

    # 4️⃣ Transcribe audio (if exists)
    transcript_segments = transcribe(video_path)

    scenes = []

    for start, end in scene_ranges:
        start_time = timestamps[start]
        end_time = timestamps[end - 1]

        # attach transcript text in this time range
        texts = [
            seg["text"]
            for seg in transcript_segments
            if start_time <= seg["start"] <= end_time
        ]

        scenes.append({
            "start": start_time,
            "end": end_time,
            "label": "scene",
            "texts": texts
        })

    return scenes
