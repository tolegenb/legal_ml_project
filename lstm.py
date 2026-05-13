"""
lstm.py — LSTM модель для multi-label классификации правовых текстов
Датасет: outputs/legal_multilabel.csv
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (Embedding, LSTM, Dense,
                                         Dropout, Bidirectional,
                                         GlobalMaxPooling1D)
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.callbacks import EarlyStopping
    print(f"[✓] TensorFlow {tf.__version__} загружен")
except ImportError:
    print("[!] Установи TensorFlow: pip install tensorflow")
    exit()

from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score,
                             hamming_loss, classification_report)

print("=" * 65)
print("  LSTM — MULTI-LABEL КЛАССИФИКАЦИЯ ПРАВОВЫХ ТЕКСТОВ")
print("=" * 65)

# ─── 1. Загрузка ─────────────────────────────────────────────────────────────
df = pd.read_csv("outputs/legal_multilabel.csv",
                 encoding="utf-8-sig", sep=";")

text_col   = "text"
label_cols = [c for c in df.columns if c != text_col]

df = df.dropna(subset=[text_col])
df = df[df[text_col].str.strip() != ""].reset_index(drop=True)

print(f"\n[✓] Загружено строк:    {len(df):,}")
print(f"    Меток (классов):    {len(label_cols)}")
print(f"    Классы: {label_cols}")
print(f"    Среднее меток/строку: {df[label_cols].sum(axis=1).mean():.2f}")

# ─── 2. Подготовка данных ────────────────────────────────────────────────────
print(f"\n─── Подготовка данных ───")

X = df[text_col].values
Y = df[label_cols].values.astype(np.float32)

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)
print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

# ─── 3. Токенизация и Padding ────────────────────────────────────────────────
print(f"\n─── Токенизация и Padding ───")

MAX_WORDS = 10000
MAX_LEN   = 128

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq  = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_LEN,
                             padding="post", truncating="post")
X_test_pad  = pad_sequences(X_test_seq,  maxlen=MAX_LEN,
                             padding="post", truncating="post")

vocab_size = min(len(tokenizer.word_index) + 1, MAX_WORDS)
print(f"  Размер словаря:  {vocab_size:,}")
print(f"  Макс. длина:     {MAX_LEN}")
print(f"  Train shape:     {X_train_pad.shape}")
print(f"  Test shape:      {X_test_pad.shape}")

# ─── 4. LSTM модель ──────────────────────────────────────────────────────────
print(f"\n─── Построение LSTM модели ───")

NUM_LABELS = len(label_cols)

model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=64,
              input_length=MAX_LEN, name="embedding"),
    Bidirectional(LSTM(64, return_sequences=True), name="bilstm"),
    GlobalMaxPooling1D(name="pooling"),
    Dropout(0.4, name="dropout_1"),
    Dense(64, activation="relu", name="dense_1"),
    Dropout(0.3, name="dropout_2"),
    Dense(NUM_LABELS, activation="sigmoid", name="output")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ─── 5. Обучение ─────────────────────────────────────────────────────────────
print(f"\n─── Обучение модели ───")

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
    verbose=1
)

history = model.fit(
    X_train_pad, Y_train,
    epochs=15,
    batch_size=32,
    validation_split=0.15,
    callbacks=[early_stop],
    verbose=1
)

# ─── 6. Оценка результатов ───────────────────────────────────────────────────
print(f"\n─── Анализ результатов ───")

Y_pred_prob = model.predict(X_test_pad, verbose=0)
Y_pred      = (Y_pred_prob >= 0.5).astype(int)

hl  = hamming_loss(Y_test, Y_pred)
f1m = f1_score(Y_test, Y_pred, average="micro", zero_division=0)
f1M = f1_score(Y_test, Y_pred, average="macro", zero_division=0)
acc = accuracy_score(Y_test, Y_pred)

print(f"\n  Exact Match Accuracy: {acc:.4f}  ({acc*100:.2f}%)")
print(f"  Hamming Loss:         {hl:.4f}  (чем меньше тем лучше)")
print(f"  F1-score (micro):     {f1m:.4f}")
print(f"  F1-score (macro):     {f1M:.4f}")

# ─── 7. Примеры предсказаний ─────────────────────────────────────────────────
print(f"\n─── Примеры предсказаний (5 строк) ───")
for i in range(min(5, len(X_test))):
    true_labels = [label_cols[j] for j in range(NUM_LABELS) if Y_test[i][j] == 1]
    pred_labels = [label_cols[j] for j in range(NUM_LABELS) if Y_pred[i][j] == 1]
    print(f"\n  Текст: {X_test[i][:80]}...")
    print(f"  Факт:  {true_labels}")
    print(f"  Пред:  {pred_labels}")

# ─── 8. Итоговый вывод ───────────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  ВЫВОД")
print(f"{'='*65}")
print(f"  Задача:          Multi-label классификация")
print(f"  Датасет:         {len(df):,} строк, {NUM_LABELS} классов")
print(f"  Модель:          Bidirectional LSTM")
print(f"  Архитектура:     Embedding({vocab_size}) → BiLSTM(64) → Dense({NUM_LABELS})")
print(f"  Словарь:         {vocab_size:,} слов")
print(f"  Точность:        {acc*100:.2f}%")
print(f"  Hamming Loss:    {hl:.4f}")
print(f"  F1 (micro):      {f1m:.4f}")
print(f"{'='*65}")

import matplotlib.pyplot as plt

# ─── График обучения ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# График Loss
axes[0].plot(history.history['loss'],     label='Train Loss', color='#2563eb', linewidth=2)
axes[0].plot(history.history['val_loss'], label='Val Loss',   color='#f59e0b', linewidth=2)
axes[0].set_title('Loss per Epoch', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# График Accuracy
axes[1].plot(history.history['accuracy'],     label='Train Accuracy', color='#2563eb', linewidth=2)
axes[1].plot(history.history['val_accuracy'], label='Val Accuracy',   color='#f59e0b', linewidth=2)
axes[1].set_title('Accuracy per Epoch', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.suptitle('LSTM Training Results — Legal Document Classification',
             fontsize=16, fontweight='bold', color='#1a3c6e')
plt.tight_layout()
plt.savefig('outputs/lstm_training_plot.png', dpi=150, bbox_inches='tight')
plt.show()
print("[✓] График сохранён: outputs/lstm_training_plot.png")