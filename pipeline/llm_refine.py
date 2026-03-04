def refine_summary(scene_summaries, llm):
    prompt = f"""
You are given factual scene summaries of a video.
Rewrite them into a concise 3–4 sentence summary.
Do not add new information.

Scene summaries:
{scene_summaries}
"""
    return llm(prompt)
