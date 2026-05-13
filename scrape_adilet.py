from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
import time
import os

# ─── Все ссылки ──────────────────────────────────────────────────────────────
URLS = [
    ("https://adilet.zan.kz/rus/docs/Z2200000108", "Закон Z2200000108"),
    ("https://adilet.zan.kz/rus/docs/H15EK00162R", "Закон H15EK00162R"),
    ("https://adilet.zan.kz/rus/docs/V2400034543", "Нормативное постановление V2400034543"),
    ("https://adilet.zan.kz/rus/docs/P2500000400", "Постановление Правительства P2500000400"),
    ("https://adilet.zan.kz/rus/docs/P1100000501", "Постановление Правительства P1100000501"),
    ("https://adilet.zan.kz/rus/docs/P090000374_", "Постановление Правительства P090000374"),
]

OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── Настройка браузера ───────────────────────────────────────────────────────
options = webdriver.ChromeOptions()
# options.add_argument("--headless")  # раскомментируйте для работы без окна
options.add_argument("--no-sandbox")
options.add_argument("--disable-dev-shm-usage")
options.add_argument("--window-size=1280,900")

driver = webdriver.Chrome(
    service=Service(ChromeDriverManager().install()),
    options=options
)

SELECTORS = [
    ".document-body",
    ".doc-content",
    "#lawtext",
    ".law-text",
    "article",
    ".content-block",
    "#content",
    "main",
]

print("=" * 60)
print(f"  Всего ссылок: {len(URLS)}")
print("=" * 60)

success = 0
failed = []

for i, (url, filename) in enumerate(URLS, 1):
    print(f"\n[{i:2}/{len(URLS)}] {filename}")
    print(f"         {url}")

    try:
        driver.get(url)

        # Пробуем все известные селекторы
        loaded = False
        for selector in SELECTORS:
            try:
                WebDriverWait(driver, 20).until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, selector))
                )
                loaded = True
                print(f"         ✓ Найден селектор: {selector}")
                break
            except:
                continue

        if not loaded:
            print(f"         ⚠ Селектор не найден — сохраняю через 5 сек")
            time.sleep(5)

        # Дополнительная пауза для полной отрисовки JS
        time.sleep(2)

        html = driver.page_source
        path = os.path.join(OUTPUT_DIR, f"{filename}.html")

        with open(path, "w", encoding="utf-8") as f:
            f.write(html)

        size_kb = len(html.encode("utf-8")) / 1024
        print(f"         ✓ Сохранено: {path} ({size_kb:.0f} КБ)")
        success += 1

    except Exception as e:
        print(f"         ✗ Ошибка: {e}")
        failed.append((url, filename))

    # Пауза между запросами чтобы не получить бан
    time.sleep(2)

driver.quit()

print("\n" + "=" * 60)
print(f"  Успешно: {success}/{len(URLS)}")
if failed:
    print(f"  Не удалось ({len(failed)}):")
    for url, name in failed:
        print(f"    - {name}: {url}")
print("=" * 60)
print("\n  Следующий шаг: python parse.py")