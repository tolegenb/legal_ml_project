"""
merge.py — Объединяет два датасета в один
Вход 1: outputs/dataset_raw.csv          (наш датасет, 16 218 строк)
Вход 2: outputs/adilet_legal_dataset.csv (датасет друга, 35 395 строк)
Выход:  outputs/dataset_merged.csv       (объединённый)
"""

import pandas as pd
import re

# ─── 1. Загружаем наш датасет ────────────────────────────────────────────────
df1 = pd.read_csv("outputs/dataset_raw.csv",
                  encoding="utf-8-sig", sep=";")
df1 = df1.dropna(subset=["cleaned_content"])
df1 = df1[df1["cleaned_content"].str.strip() != ""].reset_index(drop=True)

print(f"[✓] Наш датасет:        {len(df1):>6,} строк | классов: {df1['doc_class'].nunique()}")

# ─── 2. Загружаем датасет друга ──────────────────────────────────────────────
# FIX: автоопределение разделителя через sep=None, engine='python'
df2 = pd.read_csv("outputs/adilet_legal_dataset.csv",
                  encoding="utf-8-sig", sep=None, engine="python")
df2 = df2.dropna(subset=["content"])
df2 = df2[df2["content"].str.strip() != ""].reset_index(drop=True)

print(f"[✓] Датасет друга:      {len(df2):>6,} строк | классов: {df2['category'].nunique()}")
print(f"\n  Колонки датасета друга: {df2.columns.tolist()}")
print(f"  Классы друга: {df2['category'].unique().tolist()}")

# ─── 3. Переводим классы друга на русский ────────────────────────────────────
CATEGORY_MAP = {
    "Finance":        "Финансовое_право",
    "Social":         "Социальное_право",
    "Digital":        "Цифровое_право",
    "Administration": "Административное_право",
}

df2["doc_class"] = df2["category"].map(CATEGORY_MAP)

# Проверяем что маппинг сработал
unmapped = df2[df2["doc_class"].isna()]["category"].unique()
if len(unmapped) > 0:
    print(f"\n  [!] Не замаплены классы: {unmapped.tolist()}")
    print(f"      Добавь их в CATEGORY_MAP")

# ─── 4. Очистка текста датасета друга ────────────────────────────────────────
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r'\([^)]{1,50}\)', ' ', text)
    text = re.sub(r'[№N]\s*[\d\w\-]+', ' ', text)
    text = re.sub(r'\d{2}\.\d{2}\.\d{4}', ' ', text)
    text = re.sub(r'[^\wа-яёА-ЯЁ\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df2["cleaned_content"] = df2["content"].apply(clean_text)

# ─── 5. FIX: Заполняем недостающие колонки в df2 ─────────────────────────────
# В датасете друга нет link/document/section/chapter/article —
# заполняем значениями из имеющихся колонок или "Нет данных"

# Если в df2 есть колонка с названием документа — используем её
# Иначе ставим "Нет данных"
if "document" in df2.columns:
    df2_doc = df2["document"]
elif "title" in df2.columns:
    df2_doc = df2["title"]
elif "name" in df2.columns:
    df2_doc = df2["name"]
else:
    df2_doc = "Нет данных"

if "link" in df2.columns:
    df2_link = df2["link"]
elif "url" in df2.columns:
    df2_link = df2["url"]
else:
    df2_link = "Нет данных"

df2["link"]     = df2_link
df2["document"] = df2_doc
df2["section"]  = df2.get("section",  "Нет раздела")
df2["chapter"]  = df2.get("chapter",  "Нет главы")
df2["article"]  = df2.get("article",  "Нет статьи")

# ─── 6. Приводим к одинаковым колонкам ───────────────────────────────────────
COLS = ["link", "document", "section", "chapter",
        "article", "doc_class", "cleaned_content"]

df1_aligned = df1.reindex(columns=COLS)
df2_aligned = df2.reindex(columns=COLS)

# FIX: заполняем NaN в текстовых колонках понятными значениями
for col in ["link", "document", "section", "chapter", "article"]:
    df1_aligned[col] = df1_aligned[col].fillna("Нет данных")
    df2_aligned[col] = df2_aligned[col].fillna("Нет данных")

# ─── 7. Объединяем ───────────────────────────────────────────────────────────
merged = pd.concat([df1_aligned, df2_aligned], ignore_index=True)
merged = merged.dropna(subset=["cleaned_content", "doc_class"])
merged = merged[merged["cleaned_content"].str.strip() != ""]
merged = merged.reset_index(drop=True)

# ─── 8. Сохраняем ────────────────────────────────────────────────────────────
output_path = "outputs/dataset_merged.csv"
merged.to_csv(output_path, index=False, encoding="utf-8-sig", sep=";")

# ─── 9. Статистика ───────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  ИТОГ ОБЪЕДИНЕНИЯ")
print(f"{'='*65}")
print(f"  Наш датасет:     {len(df1_aligned):>7,} строк")
print(f"  Датасет друга:   {len(df2_aligned):>7,} строк")
print(f"  Итого:           {len(merged):>7,} строк")
print(f"  Классов:         {merged['doc_class'].nunique()}")
print(f"\n  По классам:")
for cls, cnt in merged["doc_class"].value_counts().items():
    pct = cnt / len(merged) * 100
    bar = "█" * int(pct / 3)
    print(f"    {cls:<30} {cnt:>7,} ({pct:>5.1f}%) {bar}")
print(f"\n  Сохранено: {output_path}")
print(f"{'='*65}")
print(f"\n  Следующий шаг: python preprocess.py")