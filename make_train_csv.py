"""
make_train_csv.py — Создание train.csv в формате таблицы
Вход:  outputs/dataset_processed.csv
Выход: outputs/train.csv

Формат (как оригинальный train.csv):
  text | Административное_право | Гражданское_право | ...
  текст1 | 0 | 1 | 0 | ...
  текст2 | 1 | 0 | 0 | ...
"""

import pandas as pd

print("=" * 60)
print("  СОЗДАНИЕ train.csv (таблица с колонкой на каждый класс)")
print("=" * 60)

# ─── Загрузка ─────────────────────────────────────────────────────
df = pd.read_csv("outputs/dataset_processed.csv",
                 encoding="utf-8-sig", sep=";")
df = df.dropna(subset=["processed_text", "doc_class"])
df = df[df["processed_text"].str.strip() != ""].reset_index(drop=True)

print(f"\n[✓] Загружено строк: {len(df):,}")
print(f"    Классов: {df['doc_class'].nunique()}")

# ─── Создание таблицы ─────────────────────────────────────────────
all_classes = sorted(df['doc_class'].unique())

# Строим построчно чтобы не слипалось
rows = []
for _, row in df.iterrows():
    entry = {"text": row["processed_text"]}
    for cls in all_classes:
        entry[cls] = 1 if row["doc_class"] == cls else 0
    rows.append(entry)

train = pd.DataFrame(rows)

print(f"\n  Форма таблицы: {train.shape[0]:,} строк × {train.shape[1]} колонок")
print(f"  Колонки: text + {len(all_classes)} классов")
print(f"\n  Классы и количество строк:")
for cls in all_classes:
    cnt = train[cls].sum()
    pct = cnt / len(train) * 100
    bar = "█" * int(pct / 3)
    print(f"    {cls:<30} {cnt:>6,} ({pct:>5.1f}%) {bar}")

# ─── Сохранение через ЗАПЯТУЮ (как оригинальный train.csv) ────────
output_path = "outputs/train.csv"
train.to_csv(output_path, index=False, encoding="utf-8-sig", sep=",")

print(f"\n[✓] Сохранено: {output_path}")
print(f"    Строк:   {len(train):,}")
print(f"    Колонок: {len(train.columns)} (1 текст + {len(all_classes)} классов)")
print("=" * 60)
print("\n  Откройте outputs/train.csv — таблица с отдельной")
print("  колонкой для каждого класса права (0 или 1).")
