"""
app.py — Backend: REST API для классификации правовых текстов
Запуск: uvicorn app:app --reload
API:    http://localhost:8000/predict
Docs:   http://localhost:8000/docs
"""

import re
import joblib
import numpy as np
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ─── TensorFlow ───────────────────────────────────────────────────────────────
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    HAS_LSTM = True
except ImportError:
    HAS_LSTM = False
    print("[!] TensorFlow не найден — LSTM недоступен")

# ─── FastAPI ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Legal Text Classifier API",
    description="REST API для классификации правовых текстов Республики Казахстан",
    version="1.0.0"
)

# CORS — разрешаем запросы с frontend (index.html открытый локально)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Классы ───────────────────────────────────────────────────────────────────
CLASSES = [
    "Административное_право",
    "Гражданское_право",
    "Конституционное_право",
    "Налоговое_право",
    "Общее_право",
    "Социальное_право",
    "Уголовное_право",
    "Финансовое_право",
    "Цифровое_право",
    "Экологическое_право",
]

SUBCLASSES = {
    "Административное_право": "Государственное управление",
    "Гражданское_право":      "Имущественные отношения",
    "Конституционное_право":  "Основной закон",
    "Налоговое_право":        "Налоги и сборы",
    "Общее_право":            "Общие нормы",
    "Социальное_право":       "Социальная защита",
    "Уголовное_право":        "Преступления и наказания",
    "Финансовое_право":       "Финансы и банки",
    "Цифровое_право":         "Информационные технологии",
    "Экологическое_право":    "Природопользование",
}

# ─── Стоп-слова ───────────────────────────────────────────────────────────────
STOPWORDS = {
    "и","в","во","не","что","он","на","я","с","со","как","а","то","все",
    "она","так","его","но","да","ты","к","у","же","вы","за","бы","по",
    "только","ее","мне","было","вот","от","меня","еще","нет","о","из",
    "ему","теперь","когда","даже","ну","ли","если","уже","или","ни",
    "быть","был","него","до","вас","опять","вам","ведь","там","потом",
    "себя","ничего","ей","может","они","тут","где","есть","надо","ней",
    "для","мы","тебя","их","чем","была","сам","без","чего","раз","тоже",
    "себе","под","будет","тогда","кто","этот","того","этого","какой",
    "ним","здесь","этом","один","мой","тем","чтобы","нее","сейчас",
    "были","куда","зачем","всех","никогда","можно","при","об","другой",
    "хоть","после","над","больше","тот","через","эти","нас","про",
    "всего","них","какая","много","эту","моя","свою","этой","перед",
    "том","нельзя","такой","им","более","всегда","всю","между","также",
    "либо","однако","согласно","является","являются","настоящий",
    "данный","указанный","порядке","случае","образом","республики",
    "казахстан","республика",
}

# ─── Предобработка текста ────────────────────────────────────────────────────
def preprocess(text: str) -> str:
    text = re.sub(r'\([^)]{1,50}\)', ' ', text)
    text = re.sub(r'[№N]\s*[\d\w\-]+', ' ', text)
    text = re.sub(r'\d{2}\.\d{2}\.\d{4}', ' ', text)
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'[^\wа-яёА-ЯЁ\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip().lower()
    tokens = re.findall(r'[а-яё]{3,}', text)
    tokens = [t for t in tokens if t not in STOPWORDS]
    return " ".join(tokens)

# ─── Загрузка моделей ─────────────────────────────────────────────────────────
models       = {}
vectorizer   = None
lstm_model   = None
lstm_tokenizer = None
MAX_LEN      = 128

def load_models():
    global models, vectorizer, lstm_model, lstm_tokenizer

    models_dir = Path("models")
    if not models_dir.exists():
        print("[!] Папка models/ не найдена — запусти train_models.py")
        return

    vec_path = models_dir / "vectorizer.pkl"
    if vec_path.exists():
        vectorizer = joblib.load(vec_path)
        print("[✓] Vectorizer загружен")

    for name in ["decision_tree", "random_forest", "gradient_boosting"]:
        path = models_dir / f"{name}.pkl"
        if path.exists():
            models[name] = joblib.load(path)
            print(f"[✓] {name} загружен")

    if HAS_LSTM:
        lstm_path = models_dir / "lstm_model.keras"
        tok_path  = models_dir / "lstm_tokenizer.pkl"
        if lstm_path.exists() and tok_path.exists():
            lstm_model     = load_model(str(lstm_path))
            lstm_tokenizer = joblib.load(tok_path)
            print("[✓] LSTM загружен")

load_models()

# ─── Предсказание ─────────────────────────────────────────────────────────────
def predict_classical(text: str, model_name: str) -> dict:
    if model_name not in models or vectorizer is None:
        return {"class": "Модель не загружена", "subclass": "-", "confidence": 0}
    processed = preprocess(text)
    vec  = vectorizer.transform([processed])
    pred = models[model_name].predict(vec)[0]
    try:
        proba = models[model_name].predict_proba(vec)[0]
        conf  = round(float(max(proba)) * 100, 1)
    except Exception:
        conf = 0.0
    return {
        "class":      pred,
        "subclass":   SUBCLASSES.get(pred, "-"),
        "confidence": conf
    }

def predict_lstm(text: str) -> dict:
    if lstm_model is None or lstm_tokenizer is None:
        return {"class": "LSTM не загружен", "subclass": "-", "confidence": 0}
    processed = preprocess(text)
    seq    = lstm_tokenizer.texts_to_sequences([processed])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
    proba  = lstm_model.predict(padded, verbose=0)[0]
    idx    = int(np.argmax(proba))
    pred   = CLASSES[idx]
    conf   = round(float(proba[idx]) * 100, 1)
    return {
        "class":      pred,
        "subclass":   SUBCLASSES.get(pred, "-"),
        "confidence": conf
    }

# ─── Схема запроса ───────────────────────────────────────────────────────────
class TextInput(BaseModel):
    text: str

# ─── Endpoints ───────────────────────────────────────────────────────────────
@app.get("/", response_class=FileResponse)
async def index():
    return FileResponse("frontend/index.html")

@app.post("/predict")
async def predict(data: TextInput):
    text = data.text.strip()
    if not text:
        return {"error": "Введите текст"}

    return {
        "decision_tree":     predict_classical(text, "decision_tree"),
        "random_forest":     predict_classical(text, "random_forest"),
        "gradient_boosting": predict_classical(text, "gradient_boosting"),
        "lstm":              predict_lstm(text),
    }

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "models_loaded": list(models.keys()),
        "vectorizer": vectorizer is not None,
        "lstm": lstm_model is not None,
    }