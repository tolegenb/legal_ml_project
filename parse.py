"""
parse.py — Парсит HTML файлы из папки data/ и создаёт датасет
Результат: outputs/dataset_raw.csv
"""

import os
import re
import pandas as pd
from bs4 import BeautifulSoup
from pathlib import Path

DATA_DIR = Path("data")

# Единый порядок колонок — используется везде
COLS = ["link", "document", "section", "chapter",
        "article", "doc_class", "cleaned_content"]

# ─── Назначаем класс каждому HTML файлу по названию ──────────────────────────
def get_doc_class(title: str) -> str:
    title = title.lower()
    if any(w in title for w in ['уголовн']):
        return "Уголовное_право"
    elif any(w in title for w in ['налог', 'бюджет', 'таможен']):
        return "Налоговое_право"
    elif any(w in title for w in ['труд', 'занятост']):
        return "Трудовое_право"
    elif any(w in title for w in ['гражданск', 'процессуальн']):
        return "Гражданское_право"
    elif any(w in title for w in ['предпринимател', 'коммерч']):
        return "Предпринимательское_право"
    elif any(w in title for w in ['цифров', 'информац', 'персональн', 'связ']):
        return "Цифровое_право"
    elif any(w in title for w in ['страхов', 'финанс', 'банк']):
        return "Финансовое_право"
    elif any(w in title for w in ['эколог', 'недр', 'природ', 'санитар']):
        return "Экологическое_право"
    elif any(w in title for w in ['администрат', 'правонаруш', 'лицензир']):
        return "Административное_право"
    elif any(w in title for w in ['конституц', 'наук', 'правов', 'ратификац', 'внесени']):
        return "Конституционное_право"
    else:
        return "Общее_право"


# ─── Парсер одного HTML файла ─────────────────────────────────────────────────
def parse_html(filepath: Path) -> tuple:
    with open(filepath, encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f, "html.parser")

    h1 = soup.find("h1")
    title = h1.get_text(strip=True) if h1 else filepath.stem
    doc_class = get_doc_class(title)

    elements = soup.find_all(["h3", "p"])

    parsed      = []
    cur_section = None
    cur_chapter = None
    cur_article = None

    re_section = re.compile(r'РАЗДЕЛ\s+\d+', re.IGNORECASE)
    re_chapter = re.compile(r'Глава\s+\d+',  re.IGNORECASE)
    re_article = re.compile(r'^(Статья|СТАТЬЯ|Пункт)\s+\d+', re.IGNORECASE)

    for el in elements:
        text = el.get_text(strip=True)
        if not text or len(text) < 5:
            continue

        if el.name == "h3":
            if re_article.match(text):
                cur_article = text
                continue
            if re_section.search(text):
                cur_section = text
                cur_article = None
            if re_chapter.search(text):
                cur_chapter = text
                cur_article = None
            continue

        if cur_article and el.name == "p":
            # FIX: порядок колонок совпадает с COLS
            parsed.append({
                "link":            filepath.name,
                "document":        title,
                "section":         cur_section or "Нет раздела",
                "chapter":         cur_chapter or "Нет главы",
                "article":         cur_article,
                "doc_class":       doc_class,
                "cleaned_content": text,
            })

    return parsed, title, doc_class


# ─── Главная функция ──────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  ПАРСИНГ HTML ФАЙЛОВ")
    print("=" * 65)

    html_files = list(DATA_DIR.glob("*.html"))
    print(f"\n  Найдено HTML файлов: {len(html_files)}")

    all_data = []

    for i, filepath in enumerate(html_files, 1):
        print(f"\n  [{i:>2}/{len(html_files)}] {filepath.name[:50]}")
        data, title, doc_class = parse_html(filepath)
        print(f"           Название:   {title[:55]}")
        print(f"           Класс:      {doc_class}")
        print(f"           Фрагментов: {len(data)}")
        all_data.extend(data)

    # ── Добавляем adilet_corpus_processed.csv ────────────────────────────────
    old_path = Path("outputs/adilet_corpus_processed.csv")
    if old_path.exists():
        old_df = pd.read_csv(old_path, encoding="utf-8-sig", sep=";")

        # FIX: классифицируем только строки где doc_class отсутствует или пустой
        if "doc_class" not in old_df.columns:
            old_df["doc_class"] = old_df["document"].apply(get_doc_class)
        else:
            # Заполняем только пустые значения
            mask = old_df["doc_class"].isna() | (old_df["doc_class"].str.strip() == "")
            old_df.loc[mask, "doc_class"] = old_df.loc[mask, "document"].apply(get_doc_class)

        # FIX: приводим к единому порядку колонок
        old_df = old_df.reindex(columns=COLS)

        # Заполняем NaN в метаданных
        for col in ["link", "document", "section", "chapter", "article"]:
            old_df[col] = old_df[col].fillna("Нет данных")

        old_rows = old_df.to_dict("records")
        print(f"\n  [✓] adilet_corpus_processed: {len(old_rows):,} строк добавлено")

        # Показываем как распределились классы
        cls_counts = old_df["doc_class"].value_counts()
        for cls, cnt in cls_counts.items():
            print(f"      {cls:<30} {cnt:>6,}")

        all_data.extend(old_rows)

    # ── Сохранение ────────────────────────────────────────────────────────────
    df = pd.DataFrame(all_data, columns=COLS)
    df = df.dropna(subset=["cleaned_content", "doc_class"])
    df = df[df["cleaned_content"].str.strip() != ""]
    df = df.reset_index(drop=True)

    output_path = "outputs/dataset_raw.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig", sep=";")

    # ── Статистика ────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  ИТОГ")
    print(f"{'='*65}")
    print(f"  Всего строк:  {len(df):,}")
    print(f"  Классов:      {df['doc_class'].nunique()}")
    print(f"\n  По классам:")
    for cls, cnt in df["doc_class"].value_counts().items():
        pct = cnt / len(df) * 100
        bar = "█" * int(pct / 3)
        print(f"    {cls:<30} {cnt:>6,} ({pct:>5.1f}%) {bar}")
    print(f"\n  Сохранено: {output_path}")
    print(f"{'='*65}")
    print(f"\n  Следующий шаг: python preprocess.py")


if __name__ == "__main__":
    main()