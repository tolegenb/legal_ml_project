"""
create_multilabel.py — Создаёт multi-label датасет похожий на train.csv
Вход:  outputs/dataset_processed.csv
Выход: outputs/legal_multilabel.csv

Формат как в train.csv:
- Колонка 'text' — текст статьи
- 10 колонок с классами (0 или 1) — отрасль права
"""

import pandas as pd
import numpy as np

print("=" * 65)
print("  СОЗДАНИЕ MULTI-LABEL ДАТАСЕТА")
print("=" * 65)

# ─── 1. Загружаем обработанный датасет ───────────────────────────────────────
df = pd.read_csv("outputs/dataset_processed.csv",
                 encoding="utf-8-sig", sep=";")
df = df.dropna(subset=["processed_text", "doc_class"])
df = df[df["processed_text"].str.strip() != ""].reset_index(drop=True)

print(f"\n[✓] Загружено строк: {len(df):,}")
print(f"    Классов: {df['doc_class'].nunique()}")

# ─── 2. Все классы ───────────────────────────────────────────────────────────
ALL_CLASSES = sorted(df["doc_class"].unique().tolist())
print(f"\n  Классы: {ALL_CLASSES}")

# ─── 3. Группируем по статье — одна статья может быть в нескольких классах ──
# Группируем по article + document чтобы объединить дубли
print(f"\n  Создаём multi-label матрицу...")

# Берём уникальные тексты
df_unique = df.groupby("processed_text").agg(
    doc_classes=("doc_class", lambda x: list(set(x))),
    article=("article", "first"),
    document=("document", "first"),
).reset_index()

print(f"  Уникальных текстов: {len(df_unique):,}")

# ─── 4. Создаём матрицу 0/1 ──────────────────────────────────────────────────
rows = []
for _, row in df_unique.iterrows():
    entry = {"text": row["processed_text"]}
    for cls in ALL_CLASSES:
        entry[cls] = 1 if cls in row["doc_classes"] else 0
    rows.append(entry)

result_df = pd.DataFrame(rows)

# ─── 5. Статистика ───────────────────────────────────────────────────────────
label_cols = ALL_CLASSES
avg_labels = result_df[label_cols].sum(axis=1).mean()
multi_label_count = (result_df[label_cols].sum(axis=1) > 1).sum()

print(f"\n{'='*65}")
print(f"  СТАТИСТИКА ДАТАСЕТА")
print(f"{'='*65}")
print(f"  Строк:                  {len(result_df):,}")
print(f"  Колонок (меток):        {len(label_cols)}")
print(f"  Среднее меток на строку: {avg_labels:.2f}")
print(f"  Строк с 2+ метками:     {multi_label_count:,}")
print(f"\n  Распределение меток:")
for cls in label_cols:
    cnt = result_df[cls].sum()
    pct = cnt / len(result_df) * 100
    bar = "█" * int(pct / 3)
    print(f"    {cls:<30} {cnt:>6,} ({pct:>5.1f}%) {bar}")

# ─── 6. Сохраняем ────────────────────────────────────────────────────────────
output_path = "outputs/legal_multilabel.csv"
result_df.to_csv(output_path, index=False, encoding="utf-8-sig", sep=";")

print(f"\n[✓] Датасет сохранён: {output_path}")
print(f"    Формат: text | {' | '.join(label_cols)}")
print(f"{'='*65}")
print(f"\n  Следующий шаг: python lstm.py")