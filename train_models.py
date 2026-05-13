"""
train_models.py — Обучает и сохраняет все модели в папку models/
Запускай ОДИН РАЗ перед запуском app.py
"""

import pandas as pd
import numpy as np
import joblib
import re
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (Embedding, LSTM, Dense,
                                         Dropout, Bidirectional, GlobalMaxPooling1D)
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.callbacks import EarlyStopping
    HAS_TF = True
    print(f"[✓] TensorFlow {tf.__version__}")
except ImportError:
    HAS_TF = False
    print("[!] TensorFlow не найден — LSTM пропускаем")

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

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

def preprocess(text):
    if not isinstance(text, str): return ""
    text = re.sub(r'\([^)]{1,50}\)', ' ', text)
    text = re.sub(r'[№N]\s*[\d\w\-]+', ' ', text)
    text = re.sub(r'\d{2}\.\d{2}\.\d{4}', ' ', text)
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'[^\wа-яёА-ЯЁ\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip().lower()
    tokens = re.findall(r'[а-яё]{3,}', text)
    return " ".join(t for t in tokens if t not in STOPWORDS)

print("=" * 60)
print("  ОБУЧЕНИЕ И СОХРАНЕНИЕ МОДЕЛЕЙ")
print("=" * 60)

# ─── Загрузка датасета ────────────────────────────────────────────────────────
df = pd.read_csv("outputs/dataset_processed.csv",
                 encoding="utf-8-sig", sep=";")
df = df.dropna(subset=["cleaned_content", "doc_class"])
df = df[df["cleaned_content"].str.strip() != ""].reset_index(drop=True)

# Если processed_text уже есть — используем, иначе создаём
if "processed_text" not in df.columns or df["processed_text"].isna().all():
    print("  Предобработка текста...")
    df["processed_text"] = df["cleaned_content"].apply(preprocess)
else:
    df["processed_text"] = df["processed_text"].fillna("").astype(str)

print(f"\n[✓] Загружено: {len(df):,} строк | {df['doc_class'].nunique()} классов")

# ─── Балансировка классов ────────────────────────────────────────────────────
parts = []
for cls in df["doc_class"].unique():
    subset = df[df["doc_class"] == cls]
    parts.append(subset)  # берём все строки без ограничения
df_balanced = pd.concat(parts, ignore_index=True).copy()

print(f"  После балансировки: {len(df_balanced):,} строк")
print(f"  По классам:")
for cls, cnt in df_balanced["doc_class"].value_counts().items():
    print(f"    {cls:<30} {cnt:>5,}")

# ─── FIX: train_test_split ЗДЕСЬ — до векторизации ───────────────────────────
X = df_balanced["processed_text"].values
y = df_balanced["doc_class"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Train: {len(X_train):,} | Test: {len(X_test):,}")

# ─── TF-IDF ───────────────────────────────────────────────────────────────────
print("\n  Векторизация TF-IDF...")
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)
joblib.dump(vectorizer, MODELS_DIR / "vectorizer.pkl")
print(f"  [✓] Vectorizer сохранён — shape: {X_train_vec.shape}")

# ─── Decision Tree ────────────────────────────────────────────────────────────
print("\n  Обучаем Decision Tree...")
dt = DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=42)
dt.fit(X_train_vec, y_train)
acc = accuracy_score(y_test, dt.predict(X_test_vec))
joblib.dump(dt, MODELS_DIR / "decision_tree.pkl")
print(f"  [✓] Decision Tree:      {acc*100:.2f}% — сохранён")

# ─── Random Forest ────────────────────────────────────────────────────────────
print("\n  Обучаем Random Forest...")
rf = RandomForestClassifier(
    n_estimators=100, max_depth=15,
    class_weight="balanced", random_state=42, n_jobs=-1
)
rf.fit(X_train_vec, y_train)
acc = accuracy_score(y_test, rf.predict(X_test_vec))
joblib.dump(rf, MODELS_DIR / "random_forest.pkl")
print(f"  [✓] Random Forest:      {acc*100:.2f}% — сохранён")

# ─── Gradient Boosting ────────────────────────────────────────────────────────
# SGDClassifier с loss=modified_huber работает со sparse, быстрый, даёт predict_proba
print("\n  Обучаем Gradient Boosting (SGD + modified_huber)...")
gb = SGDClassifier(
    loss="modified_huber", max_iter=200,
    class_weight="balanced", random_state=42, n_jobs=-1
)
gb.fit(X_train_vec, y_train)
acc = accuracy_score(y_test, gb.predict(X_test_vec))
joblib.dump(gb, MODELS_DIR / "gradient_boosting.pkl")
print(f"  [✓] Gradient Boosting:  {acc*100:.2f}% — сохранён")

# ─── Итоговый отчёт по классическим моделям ─────────────────────────────────
print(f"\n─── Classification Report: Random Forest ───")
print(classification_report(y_test, rf.predict(X_test_vec), zero_division=0))

# ─── LSTM ─────────────────────────────────────────────────────────────────────
if HAS_TF:
    print("\n  Обучаем LSTM...")

    ml_path = Path("outputs/legal_multilabel.csv")
    if ml_path.exists():
        ml_df = pd.read_csv(ml_path, encoding="utf-8-sig", sep=";")
        ml_df = ml_df.dropna(subset=["text"])
        ml_df = ml_df[ml_df["text"].str.strip() != ""].reset_index(drop=True)

        label_cols = [c for c in ml_df.columns if c != "text"]
        X_ml = ml_df["text"].values
        Y_ml = ml_df[label_cols].values.astype(np.float32)

        print(f"  LSTM датасет: {len(ml_df):,} строк | {len(label_cols)} меток")
        print(f"  Метки: {label_cols}")

        X_ml_train, X_ml_test, Y_ml_train, Y_ml_test = train_test_split(
            X_ml, Y_ml, test_size=0.2, random_state=42
        )

        MAX_WORDS = 10000
        MAX_LEN   = 128

        tok = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
        tok.fit_on_texts(X_ml_train)

        X_ml_train_pad = pad_sequences(
            tok.texts_to_sequences(X_ml_train),
            maxlen=MAX_LEN, padding="post", truncating="post"
        )
        X_ml_test_pad = pad_sequences(
            tok.texts_to_sequences(X_ml_test),
            maxlen=MAX_LEN, padding="post", truncating="post"
        )

        vocab_size = min(len(tok.word_index) + 1, MAX_WORDS)

        lstm_model = Sequential([
            Embedding(vocab_size, 64, input_length=MAX_LEN),
            Bidirectional(LSTM(64, return_sequences=True)),
            GlobalMaxPooling1D(),
            Dropout(0.4),
            Dense(64, activation="relu"),
            Dropout(0.3),
            Dense(len(label_cols), activation="sigmoid")
        ])
        lstm_model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )
        lstm_model.summary()

        lstm_model.fit(
            X_ml_train_pad, Y_ml_train,
            epochs=15, batch_size=32,
            validation_split=0.15,
            callbacks=[EarlyStopping(patience=3, restore_best_weights=True,
                                     verbose=1)],
            verbose=1
        )

        lstm_model.save(MODELS_DIR / "lstm_model.keras")
        joblib.dump(tok, MODELS_DIR / "lstm_tokenizer.pkl")
        print(f"  [✓] LSTM сохранён → models/lstm_model.keras")

    else:
        print("  [!] outputs/legal_multilabel.csv не найден")
        print("      Запусти сначала: python create_multilabel.py")
else:
    print("\n  [!] LSTM пропущен — TensorFlow не установлен")

# ─── Итог ────────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  ВСЕ МОДЕЛИ СОХРАНЕНЫ → папка models/")
print(f"{'='*60}")
saved = list(MODELS_DIR.glob("*.pkl")) + list(MODELS_DIR.glob("*.keras"))
for f in sorted(saved):
    size_kb = f.stat().st_size // 1024
    print(f"  {f.name:<35} {size_kb:>6} KB")
print(f"{'='*60}")
print(f"\n  Следующий шаг: uvicorn app:app --reload")
