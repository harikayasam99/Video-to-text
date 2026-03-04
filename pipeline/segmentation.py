from sentence_transformers import SentenceTransformer
import numpy as np

embedder = SentenceTransformer("all-MiniLM-L6-v2")

def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def segment_scenes(
    transcript_segments,
    clip_events,
    min_duration=10,
    threshold=0.75
):
    scenes = []
    current = {
        "start": transcript_segments[0]["start"],
        "texts": [],
        "label": clip_events[0]["label"]
    }

    prev_emb = embedder.encode(transcript_segments[0]["text"])

    for seg, clip in zip(transcript_segments, clip_events):
        emb = embedder.encode(seg["text"])
        sim = cosine(prev_emb, emb)

        if sim < threshold or clip["label"] != current["label"]:
            current["end"] = seg["start"]
            scenes.append(current)
            current = {
                "start": seg["start"],
                "texts": [],
                "label": clip["label"]
            }

        current["texts"].append(seg["text"])
        prev_emb = emb

    current["end"] = transcript_segments[-1]["end"]
    scenes.append(current)

    return scenes
