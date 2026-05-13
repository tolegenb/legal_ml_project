"""
classify.py — Многоклассовая классификация правовых текстов
Датасет: outputs/dataset_processed.csv
Модели: LogisticRegression, SVM, DecisionTree, RandomForest, GradientBoosting, XGBoost
"""

import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, f1_score, classification_report)
from sklearn.preprocessing import LabelEncoder

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[!] XGBoost не найден: pip install xgboost")

print("=" * 70)
print("  МНОГОКЛАССОВАЯ КЛАССИФИКАЦИЯ ПРАВОВЫХ ТЕКСТОВ")
print("=" * 70)

# ─── 1. Загрузка ─────────────────────────────────────────────────────────────
df = pd.read_csv("outputs/dataset_processed.csv",
                 encoding="utf-8-sig", sep=";")
df = df.dropna(subset=["processed_text"])
df = df[df["processed_text"].str.strip() != ""].reset_index(drop=True)

print(f"\n[✓] Загружено строк: {len(df):,}")
n_classes = df["doc_class"].nunique()
print(f"    Классов: {n_classes}")

print(f"\n─── Целевая переменная: doc_class ───")
for cls, cnt in df["doc_class"].value_counts().items():
    pct = cnt / len(df) * 100
    bar = "█" * int(pct / 3)
    print(f"  {cls:<30} {cnt:>6,} ({pct:>5.1f}%) {bar}")

# ─── 2. Тип задачи ───────────────────────────────────────────────────────────
print(f"\n─── Тип задачи ───")
print(f"  Количество классов: {n_classes}")
if n_classes == 2:
    print(f"  Тип: БИНАРНАЯ КЛАССИФИКАЦИЯ")
else:
    print(f"  Тип: МНОГОКЛАССОВАЯ КЛАССИФИКАЦИЯ")
    print(f"  Обоснование: {n_classes} тематических классов правовых документов")
    print(f"  Каждый класс = отдельная отрасль права РК")

# ─── 3. Подготовка данных — берём макс 2000 строк на класс ──────────────────
print(f"\n─── Подготовка данных ───")

X = df["processed_text"]
y = df["doc_class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Train: {len(X_train):,} строк (80%)")
print(f"  Test:  {len(X_test):,} строк (20%)")

# ─── 4. Векторизация TF-IDF ──────────────────────────────────────────────────
print(f"\n─── Векторизация TF-IDF ───")

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)
print(f"  Размер матрицы Train: {X_train_vec.shape}")
print(f"  Размер матрицы Test:  {X_test_vec.shape}")
print(f"  Топ-10 признаков: {vectorizer.get_feature_names_out()[:10].tolist()}")

# LabelEncoder для XGBoost
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc  = le.transform(y_test)

# ─── 5. Все модели ───────────────────────────────────────────────────────────
models = [
    ("LogisticRegression",
     LogisticRegression(max_iter=5000, class_weight="balanced",
                        C=1.0, random_state=42, solver="lbfgs",
                        n_jobs=-1)),
    ("Support Vector Machine",
     LinearSVC(max_iter=2000, class_weight="balanced", random_state=42)),
    ("Decision Tree",
     DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=42)),
    ("Random Forest",
     RandomForestClassifier(n_estimators=50, max_depth=15,
                            class_weight="balanced",
                            random_state=42, n_jobs=1)),
    ("Gradient Boosting",
     GradientBoostingClassifier(n_estimators=50, max_depth=4,
                                subsample=0.8, random_state=42)),
]
if HAS_XGB:
    models.append(("XGBoost",
                   XGBClassifier(n_estimators=50, max_depth=4,
                                 random_state=42, eval_metric="mlogloss",
                                 verbosity=0)))

# ─── 6. Обучение и оценка ────────────────────────────────────────────────────
print(f"\n{'='*70}")
print(f"  ОБУЧЕНИЕ МОДЕЛЕЙ")
print(f"{'='*70}")

results = []

for name, model in models:
    print(f"\n  [{name}]")
    print(f"  Обучаем...", end=" ", flush=True)

    try:
        if name == "XGBoost":
            model.fit(X_train_vec, y_train_enc)
            y_pred = le.inverse_transform(model.predict(X_test_vec))
        else:
            model.fit(X_train_vec, y_train)
            y_pred = model.predict(X_test_vec)

        acc = accuracy_score(y_test, y_pred)
        f1m = f1_score(y_test, y_pred, average="macro",    zero_division=0)
        f1w = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        results.append({
            "Method":      name,
            "Row count":   len(df),
            "Accuracy":    f"{acc*100:.2f}%",
            "F1-macro":    f"{f1m:.4f}",
            "F1-weighted": f"{f1w:.4f}",
        })
        print(f"✓  Accuracy: {acc*100:.2f}%  F1-macro: {f1m:.4f}")

    except MemoryError:
        print(f"✗  Недостаточно памяти — пропускаем")
        results.append({
            "Method": name, "Row count": len(df),
            "Accuracy": "MemoryError", "F1-macro": "-", "F1-weighted": "-"
        })

# ─── 7. Итоговая таблица ─────────────────────────────────────────────────────
print(f"\n{'='*70}")
print(f"  ИТОГОВАЯ ТАБЛИЦА (для преподавателя)")
print(f"{'='*70}")
print(f"  {'Method':<25} {'Row count':>9} {'Accuracy':>10} {'F1-macro':>10} {'F1-weighted':>12}")
print("-" * 70)
for r in results:
    print(f"  {r['Method']:<25} {r['Row count']:>9,} "
          f"{r['Accuracy']:>10} {r['F1-macro']:>10} {r['F1-weighted']:>12}")
print("=" * 70)

valid = [r for r in results if r["Accuracy"] != "MemoryError"]
if valid:
    best = max(valid, key=lambda x: float(x["Accuracy"].replace("%", "")))
    print(f"\n  Лучшая модель: {best['Method']} — {best['Accuracy']}")

    # ─── 8. Детальный отчёт ──────────────────────────────────────────────────
    print(f"\n─── Classification Report: {best['Method']} ───")
    best_model = dict(models)[best['Method']]
    y_pred_best = (le.inverse_transform(best_model.predict(X_test_vec))
                   if best['Method'] == "XGBoost"
                   else best_model.predict(X_test_vec))
    print(classification_report(y_test, y_pred_best, zero_division=0))

# ─── 9. Вывод ────────────────────────────────────────────────────────────────
print(f"{'='*70}")
print(f"  ВЫВОД")
print(f"{'='*70}")
print(f"  Тип задачи:    Многоклассовая классификация ({n_classes} классов)")
print(f"  Датасет:       {len(df):,} строк (сбалансированный)")
print(f"  Векторизация:  TF-IDF (5 000 признаков, биграммы)")
if valid:
    print(f"  Лучшая модель: {best['Method']} — {best['Accuracy']}")
print(f"{'='*70}")

# ─── 10. Сохранение таблицы ──────────────────────────────────────────────────
pd.DataFrame(results).to_csv(
    "outputs/results_table.csv",
    index=False, encoding="utf-8-sig", sep=";"
)
print(f"\n[✓] Таблица сохранена: outputs/results_table.csv")