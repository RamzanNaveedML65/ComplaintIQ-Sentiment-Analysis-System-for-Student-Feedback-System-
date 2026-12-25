import spaces  # must be imported before torch (needed for ZeroGPU)
import re, torch, pandas as pd
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

sentiment_model = pipeline("text-classification",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest", device=DEVICE, top_k=None)
topic_model = pipeline("zero-shot-classification",
    model="MoritzLaurer/deberta-v3-base-zeroshot-v2.0", device=DEVICE)
ner_model = pipeline("token-classification",
    model="dslim/bert-base-NER", device=DEVICE, aggregation_strategy="simple")
SUM_ID = "sshleifer/distilbart-cnn-12-6"
sum_tok = AutoTokenizer.from_pretrained(SUM_ID)
sum_model = AutoModelForSeq2SeqLM.from_pretrained(SUM_ID).to(DEVICE)

CATEGORIES = {   # department -> risk weight
    "fees and payments": 10, "exams and grades": 15, "IT and internet": 5,
    "hostel and transport": 10, "faculty and teaching": 10, "safety and harassment": 30}
URGENT = ["urgent", "immediately", "today", "tomorrow", "deadline", "harass", "harassed",
          "threat", "threatened", "unsafe", "fire", "injured", "blocked", "failed"]
PII = {"EMAIL": r"[\w.+-]+@[\w-]+\.[\w.]+",
       "CNIC": r"\b\d{5}-\d{7}-\d\b",
       "PHONE": r"(?:\+92|\b0)3\d{2}[- ]?\d{7}\b"}

def mask_pii(text):
    for tag, pattern in PII.items():
        text = re.sub(pattern, f"[{tag}]", text)
    return text

def summarize(text):
    if len(text.split()) < 40:
        return text
    x = sum_tok(text, return_tensors="pt", truncation=True, max_length=1024).to(DEVICE)
    y = sum_model.generate(**x, max_new_tokens=60, min_length=10, num_beams=4)
    return sum_tok.decode(y[0], skip_special_tokens=True).strip()

@spaces.GPU
def analyze(text):
    clean = mask_pii(" ".join(str(text).split()))[:2000]
    if len(clean.split()) < 3:
        raise ValueError("Please write at least 3 words.")
    scores = {r["label"].lower(): r["score"] for r in sentiment_model([clean])[0]}
    mood = max(scores, key=scores.get)
    topic = topic_model(clean, list(CATEGORIES), hypothesis_template="This complaint is about {}.")
    category, confidence = topic["labels"][0], topic["scores"][0]
    entities = [f'{e["word"]} ({e["entity_group"]})' for e in ner_model(clean)]
    hits = [w for w in URGENT if re.search(rf"\b{w}\b", clean.lower())]

    score = round(min(100, 45 * scores.get("negative", 0) + min(30, 15 * len(hits))
                      + CATEGORIES[category]))
    safety = category == "safety and harassment" and confidence >= 0.45
    priority = "HIGH" if score >= 60 or safety else "MEDIUM" if score >= 35 else "LOW"
    review = confidence < 0.45 or safety
    eta = {"HIGH": "4 hours", "MEDIUM": "2 working days", "LOW": "5 working days"}[priority]
    reply = (f"Thank you for contacting us. Your complaint has been forwarded to the "
             f"{category} team. Priority: {priority}. Expected response within {eta}.")
    return {"priority": priority, "score": score, "category": category,
            "confidence": round(confidence, 2), "sentiment": mood,
            "urgent_words": ", ".join(hits) or "none",
            "entities": ", ".join(entities) or "none",
            "human_review": "Yes" if review else "No",
            "summary": summarize(clean), "masked_text": clean, "reply": reply}

def analyze_batch(texts):
    df = pd.DataFrame([analyze(t) for t in texts])
    return df.sort_values("score", ascending=False).reset_index(drop=True)
