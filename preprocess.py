"""
preprocess.py — Предобработка текста
Вход:  outputs/dataset_raw.csv
Выход: outputs/dataset_processed.csv
"""

import pandas as pd
import re

try:
    import pymorphy3 as pymorphy2
    morph = pymorphy2.MorphAnalyzer()
    USE_LEMMA = True
    print("[✓] pymorphy3 загружен — лемматизация включена")
except ImportError:
    USE_LEMMA = False
    print("[!] pymorphy3 не найден: pip install pymorphy3")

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


# ─── Очистка ─────────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r'\([^)]{1,50}\)', ' ', text)
    text = re.sub(r'[№N]\s*[\d\w\-]+', ' ', text)
    text = re.sub(r'\d{2}\.\d{2}\.\d{4}', ' ', text)
    text = re.sub(r'\b\d{4}\s*г\.?\b', ' ', text)
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'[^\wа-яёА-ЯЁ\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ─── Токенизация ──────────────────────────────────────────────────────────────
def tokenize(text: str) -> list:
    return re.findall(r'[а-яё]{3,}', text.lower())


# ─── Удаление стоп-слов ───────────────────────────────────────────────────────
def remove_stopwords(tokens: list) -> list:
    return [t for t in tokens if t not in STOPWORDS]


# ─── Лемматизация ────────────────────────────────────────────────────────────
def lemmatize(tokens: list) -> list:
    if not USE_LEMMA:
        return tokens
    result = []
    for token in tokens:
        try:
            parsed = morph.parse(token)
            result.append(parsed[0].normal_form if parsed else token)
        except Exception:
            result.append(token)
    return result


# ─── Pipeline для одной строки ────────────────────────────────────────────────
def process(text: str) -> str:
    cleaned  = clean_text(text)
    tokens   = tokenize(cleaned)
    filtered = remove_stopwords(tokens)
    lemmas   = lemmatize(filtered)
    return " ".join(lemmas)


# ─── Главная функция ──────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  ПРЕДОБРАБОТКА ТЕКСТА")
    print("=" * 65)

    df = pd.read_csv("outputs/dataset_merged.csv",
                     encoding="utf-8-sig", sep=";")
    df = df.dropna(subset=["cleaned_content"])
    df = df[df["cleaned_content"].str.strip() != ""].reset_index(drop=True)

    print(f"\n[✓] Загружено строк: {len(df):,}")
    print(f"    Классов: {df['doc_class'].nunique()}")

    print(f"\n  Обработка текста...")
    processed = []
    for i, text in enumerate(df["cleaned_content"]):
        processed.append(process(str(text)))
        if (i + 1) % 1000 == 0:
            print(f"    Обработано: {i+1:,}/{len(df):,}")

    df["processed_text"] = processed

    # Убираем пустые после обработки
    df = df[df["processed_text"].str.strip() != ""].reset_index(drop=True)

    output_path = "outputs/dataset_processed.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig", sep=";")

    print(f"\n[✓] Сохранено: {output_path}")
    print(f"\n{'='*65}")
    print(f"  СТАТИСТИКА")
    print(f"{'='*65}")
    print(f"  Строк:   {len(df):,}")
    print(f"  Классов: {df['doc_class'].nunique()}")
    print(f"\n  По классам:")
    for cls, cnt in df["doc_class"].value_counts().items():
        pct = cnt / len(df) * 100
        bar = "█" * int(pct / 3)
        print(f"    {cls:<30} {cnt:>6,} ({pct:>5.1f}%) {bar}")
    print(f"{'='*65}")
    print(f"\n  Следующий шаг: python classify.py")


if __name__ == "__main__":
    main()
