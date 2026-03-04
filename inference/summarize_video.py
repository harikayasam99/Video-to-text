import sys
import json

from pipeline.summarizer import (
    build_scene_context,
    summarize_scene,
    summarize_video
)

# these would come from your existing pipeline
from pipeline.scenes import get_scenes
from pipeline.frames import load_objects_and_captions

def main(video_path):
    scenes = get_scenes(video_path)
    objects, captions = load_objects_and_captions(video_path)

    scene_summaries = []

    for scene in scenes:
        context = build_scene_context(scene, objects, captions)
        scene_summary = summarize_scene(context)
        scene_summaries.append(scene_summary)

    video_summary = summarize_video(scene_summaries)

    result = {
        "summary": video_summary,
        "scenes": scene_summaries
    }

    print(json.dumps(result))

if __name__ == "__main__":
    main(sys.argv[1])
