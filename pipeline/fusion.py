def fuse(scene, objects, captions):
    return {
        "start": scene["start"],
        "end": scene["end"],
        "topic": scene["label"],
        "key_points": list(set(scene["texts"]))[:5],
        "objects": list(set(objects)),
        "visual_summary": captions[:2]
    }
