from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "facebook/nllb-200-distilled-600M"

LANG_MAP = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "te": "tel_Telu",
    "ta": "tam_Taml",
    "fr": "fra_Latn"
}

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)


def translate(text: str, target_lang: str) -> str:
    if target_lang == "en":
        return text

    if target_lang not in LANG_MAP:
        return text

    target_lang_code = LANG_MAP[target_lang]

    # Set source language
    tokenizer.src_lang = "eng_Latn"

    inputs = tokenizer(text, return_tensors="pt")

    generated_tokens = model.generate(
        **inputs,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids(target_lang_code),
        max_length=256
    )

    return tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
