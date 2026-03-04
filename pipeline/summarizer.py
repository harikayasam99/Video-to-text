from collections import Counter

IGNORED_OBJECTS = {
    "person", "dining table", "table", "chair",
    "wall", "floor", "room"
}

def clean_objects(objects):
    filtered = [o for o in objects if o not in IGNORED_OBJECTS]
    return [o for o, _ in Counter(filtered).most_common(4)]


def extract_main_action(captions):
    if not captions:
        return "preparing food"

    captions = sorted(captions, key=len, reverse=True)
    best = captions[0].lower()

    if "cut" in best or "slice" in best or "chop" in best:
        return best.replace("a person is ", "").replace("a person ", "")

    return best


def summarize_video(objects, captions):
    main_objects = clean_objects(objects)
    action = extract_main_action(captions)

    summary = "A person is " + action

    if main_objects:
        summary += f", using items such as {', '.join(main_objects)}."

    return summary.capitalize()
