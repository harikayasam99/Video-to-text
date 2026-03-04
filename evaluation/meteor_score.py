from nltk.translate.meteor_score import meteor_score

def compute_meteor(reference, generated):
    return meteor_score([reference], generated)
