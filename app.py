import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import re
import json
import html
import urllib.parse
from pathlib import Path
import numpy as np
import contractions
import tensorflow as tf
import keras_nlp
from tokenizers import BertWordPieceTokenizer
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from langdetect import detect, LangDetectException

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "inference_config.json"
MODEL_PATH = BASE_DIR / "disaster_distilbert_preset"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CONFIG = json.load(f)

OPTIMAL_THRESHOLD = float(CONFIG["optimal_threshold"])  # 0.4708
MAX_SEQ_LEN = int(CONFIG.get("max_sequence_length", 160))
DISASTER_ABBREV = CONFIG["disaster_abbrev"]
ENCODING_FIXES = CONFIG["encoding_fixes"]
VALID_LOCATIONS = set(CONFIG["valid_locations"])

# 1. Load the saved DistilBERT classifier
classifier = keras_nlp.models.TextClassifier.from_preset(
    str(MODEL_PATH),
    preprocessor=None
)

# 2. Load the saved WordPiece vocabulary directly (bypasses tensorflow-text on Windows!)
vocab_candidates = list(MODEL_PATH.rglob("vocabulary.txt"))
if not vocab_candidates:
    raise FileNotFoundError(f"Could not find vocabulary.txt inside {MODEL_PATH}")

wp_tokenizer = BertWordPieceTokenizer(str(vocab_candidates[0]), lowercase=True)
wp_tokenizer.enable_truncation(max_length=MAX_SEQ_LEN)
wp_tokenizer.enable_padding(length=MAX_SEQ_LEN, pad_id=0, pad_token="[PAD]")

CATEGORY_KEYWORDS = {
    "flood": ["flood", "flooding", "tsunami", "storm", "hurricane", "typhoon", "rain", "water rising", "deluge", "inundation"],
    "fire": ["fire", "wildfire", "blaze", "burning", "smoke", "arson", "flames", "forest fire"],
    "earthquake": ["earthquake", "quake", "tremor", "seismic", "aftershock", "epicenter"],
    "accident": ["crash", "collision", "derailment", "wreck", "explosion", "collapsed", "sinkhole", "accident"],
    "medical_emergency": ["casualties", "injured", "evacuation", "emergency", "rescue", "ambulance", "fatalities", "outbreak"]
}

app = FastAPI(
    title="Disaster Tweet Classifier API",
    description="Real-time disaster detection using fine-tuned DistilBERT v2 (F1: 0.8029)",
    version="2.0.0"
)

# Enable CORS so any frontend (Streamlit, React, HTML) can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class TweetRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=500,
        json_schema_extra={"example": "Help! There is a flood near my house. Water is rising fast. Please send help!"}
    )
    keyword: str | None = Field(default=None, json_schema_extra={"example": "flood"})
    location: str | None = Field(default=None, json_schema_extra={"example": "Mumbai, India"})

class PredictionResponse(BaseModel):
    label: str
    confidence: float
    disaster_probability: float
    category: str
    language: str
    threshold_used: float

def preprocess_text(text: str, keyword: str | None = None, location: str | None = None) -> str:
    clean = html.unescape(str(text))
    for bad, good in ENCODING_FIXES.items():
        clean = re.sub(bad, good, clean)
    clean = contractions.fix(clean)
    clean = re.sub(r"https?://\S+|www\.\S+", "http", clean)
    clean = re.sub(r"@\w+", "@user", clean)
    clean = re.sub(
        r"#\w+",
        lambda m: re.sub(r"([a-z])([A-Z])", r"\1 \2", m.group(0).lstrip("#")),
        clean
    )

    tokens = []
    for tok in clean.split():
        low = tok.lower().strip(".,!?;:\"'()")
        if low in DISASTER_ABBREV:
            tokens.append(DISASTER_ABBREV[low])
        else:
            tokens.append(re.sub(r"(.)\1{2,}", r"\1\1", tok))
    clean_body = re.sub(r"\s+", " ", " ".join(tokens)).strip()

    meta_parts = []
    if keyword and keyword.strip():
        meta_parts.append(urllib.parse.unquote(keyword).strip())
    if location and location.strip().lower() in VALID_LOCATIONS:
        meta_parts.append(location.strip())

    return f"{' | '.join(meta_parts)} : {clean_body}" if meta_parts else clean_body

def infer_category(text: str, is_disaster: bool) -> str:
    if not is_disaster:
        return "none"
    lower_text = text.lower()
    for category, terms in CATEGORY_KEYWORDS.items():
        if any(term in lower_text for term in terms):
            return category
    return "general_disaster"

def detect_language(text: str) -> str:
    try:
        return detect(text)
    except LangDetectException:
        return "en"

@app.get("/")
def health_check():
    return {
        "status": "online",
        "model": CONFIG["model_name"],
        "threshold": OPTIMAL_THRESHOLD,
        "validation_metrics": CONFIG["validation_metrics"]
    }

@app.post("/predict", response_model=PredictionResponse)
def predict_tweet(payload: TweetRequest):
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Tweet text cannot be empty.")

    try:
        cleaned = preprocess_text(payload.text, payload.keyword, payload.location)

        # Tokenize using Rust BertWordPieceTokenizer (bypasses tf_text on Windows)
        encoded = wp_tokenizer.encode(cleaned)
        model_inputs = {
            "token_ids": np.array([encoded.ids], dtype=np.int32),
            "padding_mask": np.array([encoded.attention_mask], dtype=np.int32),
        }

        # Passing a dict of token_ids + padding_mask bypasses classifier.preprocessor directly
        logits = classifier.predict(model_inputs, verbose=0)
        probs = tf.nn.softmax(logits, axis=-1).numpy()[0]

        disaster_prob = float(probs[1])
        is_disaster = disaster_prob >= OPTIMAL_THRESHOLD

        return PredictionResponse(
            label="disaster" if is_disaster else "not_disaster",
            confidence=round(disaster_prob if is_disaster else float(probs[0]), 4),
            disaster_probability=round(disaster_prob, 4),
            category=infer_category(payload.text, is_disaster),
            language=detect_language(payload.text),
            threshold_used=OPTIMAL_THRESHOLD
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {type(e).__name__}: {str(e)}")