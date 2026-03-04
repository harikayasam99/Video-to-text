import json
import nltk
from nltk.translate.meteor_score import meteor_score
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer

# Download required NLTK data
nltk.download("wordnet")
nltk.download("omw-1.4")

# ---------- LOAD FILES ----------
with open("evaluation/results.json", "r") as f:
    generated = json.load(f)

with open("evaluation/ground_truth.json", "r") as f:
    reference = json.load(f)

# ---------- MODELS ----------
embedder = SentenceTransformer("all-MiniLM-L6-v2")
rouge = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)

cosine_scores = []
meteor_scores = []
rouge1_scores = []
rougeL_scores = []

# ---------- EVALUATION ----------
for video, gen_summary in generated.items():
    if video not in reference:
        continue

    ref_summary = reference[video]

    # ---- Cosine Similarity ----
    emb_gen = embedder.encode([gen_summary])
    emb_ref = embedder.encode([ref_summary])
    cos_score = cosine_similarity(emb_gen, emb_ref)[0][0]
    cosine_scores.append(cos_score)

    # ---- METEOR ----
    meteor = meteor_score([ref_summary.split()], gen_summary.split())
    meteor_scores.append(meteor)

    # ---- ROUGE ----
    rouge_scores = rouge.score(ref_summary, gen_summary)
    rouge1_scores.append(rouge_scores["rouge1"].fmeasure)
    rougeL_scores.append(rouge_scores["rougeL"].fmeasure)

    print(f"\nVideo: {video}")
    print(f"Cosine Similarity : {cos_score:.4f}")
    print(f"METEOR Score     : {meteor:.4f}")
    print(f"ROUGE-1 F1       : {rouge_scores['rouge1'].fmeasure:.4f}")
    print(f"ROUGE-L F1       : {rouge_scores['rougeL'].fmeasure:.4f}")

# ---------- FINAL AVERAGES ----------
print("\n====== FINAL AVERAGE SCORES ======")
print(f"Avg Cosine Similarity : {sum(cosine_scores)/len(cosine_scores):.4f}")
print(f"Avg METEOR Score      : {sum(meteor_scores)/len(meteor_scores):.4f}")
print(f"Avg ROUGE-1 F1        : {sum(rouge1_scores)/len(rouge1_scores):.4f}")
print(f"Avg ROUGE-L F1        : {sum(rougeL_scores)/len(rougeL_scores):.4f}")
