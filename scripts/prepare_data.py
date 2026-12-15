"""Импорт обучающей выборки и сбор отзывов для разметки."""

import argparse
import random
import re
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import requests
from common import PHOTOS, SEED, TEXTS, new_folder, write_rows
from text_utils import NearIndex, normalize, source_rows

APPS = {
    "310633997": "WhatsApp Messenger",
    "686449807": "Telegram Messenger",
    "472650686": "Яндекс Go",
    "313877526": "Яндекс Карты",
    "520797969": "Яндекс Музыка",
    "407804998": "OZON",
    "597880187": "WILDBERRIES",
    "1367959794": "Госуслуги",
    "894649641": "Додо Пицца",
    "481627348": "2ГИС",
    "477718890": "Кинопоиск",
    "1078986931": "Яндекс Еда",
    "1323957120": "Granny",
    "1479175321": "Granny: Chapter Two",
    "1570525877": "The Baby In Yellow",
    "631771776": "Eyes: Хоррор-игра",
    "1557035248": "The Ghost - Multiplayer Horror",
    "941143328": "Five Nights at Freddy's 2",
}
CONTACT = re.compile(
    r"https?://|www\.|[\w.+-]+@[\w.-]+\.[a-zа-я]{2,}|(?<!\w)@\w{3,}"
    r"|(?<!\w)(?:\+?7|8)[\s(-]*\d{3}[\s)-]*\d{3}[-\s]*\d{2}[-\s]*\d{2}(?!\w)",
    re.IGNORECASE,
)


def prepare_text(text):
    """Заменяет лишние пробелы и переносы строк одним пробелом."""
    return " ".join(text.split())


def rejection_reason(text):
    """Проверяет длину, язык и наличие контактов в отзыве."""
    if not 40 <= len(text) <= 1500:
        return "length_outside_40_1500"
    letters = sum(ch.isalpha() for ch in text)
    russian = len(re.findall(r"[а-яё]", text, re.IGNORECASE))
    if (
        not letters
        or russian / letters < 0.65
        or len(re.findall(r"[а-яё]+", text, re.IGNORECASE)) < 6
    ):
        return "not_enough_russian_text"
    if CONTACT.search(text):
        return "contact_or_external_link"
    return None


def reviews(app_id, page):
    """Читает страницу отзывов из магазина приложений."""
    url = (
        f"https://itunes.apple.com/ru/rss/customerreviews/page={page}/"
        f"id={app_id}/sortby=mostrecent/json"
    )
    response = requests.get(url, timeout=40)
    response.raise_for_status()
    entries = response.json()["feed"].get("entry", [])
    if isinstance(entries, dict):
        entries = [entries]
    for entry in entries:
        if "im:rating" not in entry:
            continue
        yield {
            "text": prepare_text(entry["content"]["label"]),
            "app_name": APPS[app_id],
            "source_record_id": entry["id"]["label"],
            "updated_at": entry["updated"]["label"],
            "source_url": url,
            "accessed_at": datetime.now(UTC).date().isoformat(),
            "license": "not_specified",
        }


def collect(limit, pages):
    """Чередует приложения и сохраняет новые отзывы вместе с источниками."""
    index = NearIndex()
    for row in source_rows():
        clean = normalize(row["text"])
        index.add(clean)

    selected = []
    rng = random.Random(SEED)
    for page in range(1, pages + 1):
        apps = list(APPS)
        rng.shuffle(apps)
        batches = [list(reviews(app, page)) for app in apps]
        for batch in batches:
            rng.shuffle(batch)
        while any(batches) and len(selected) < limit:
            for batch in batches:
                if not batch or len(selected) >= limit:
                    continue
                row = batch.pop()
                clean = normalize(row["text"])
                if rejection_reason(row["text"]) or index.reason(clean):
                    continue
                index.add(clean)
                selected.append(row)
        if len(selected) >= limit:
            break

    if not selected:
        raise ValueError("Подходящих отзывов нет")
    folder = new_folder("reviews")
    write_rows(folder / "sources.csv", list(selected[0]), selected)
    blank = ({"text": row["text"], "label": ""} for row in selected)
    write_rows(folder / "reviews.csv", ["text", "label"], blank)
    return folder


def extract_train(archive, output, expected=11068):
    """Извлекает только учебные фото и парные файлы разметки."""
    with zipfile.ZipFile(archive) as data:
        root = (
            "data/raw/potholes/" if "data/raw/potholes/data.yaml" in data.NameToInfo else ""
        )
        if "potholes-detection-d4rma" not in data.read(root + "data.yaml").decode():
            raise ValueError("В архиве другой набор Roboflow")
        selected = {}
        for folder, ext in [("images", ".jpg"), ("labels", ".txt")]:
            prefix = root + f"train/{folder}/"
            files = [n for n in data.namelist() if n.startswith(prefix) and n.endswith(ext)]
            if (
                len(files) != expected
                or len({Path(n).stem.casefold() for n in files}) != expected
            ):
                raise ValueError(
                    f"В train/{folder} нужно {expected} файлов, получено {len(files)}"
                )
            if any(
                Path(n).parent.as_posix() != prefix[:-1]
                or data.getinfo(n).file_size > 16000000
                for n in files
            ):
                raise ValueError("Проверьте размер и путь учебного файла")
            selected[folder] = {Path(n).stem: n for n in files}
        if selected["images"].keys() != selected["labels"].keys():
            raise ValueError("Имена фото и файлов разметки расходятся")
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            for folder, items in selected.items():
                target = Path(temp) / "train" / folder
                target.mkdir(parents=True)
                for name in items.values():
                    (target / Path(name).name).write_bytes(data.read(name))
            Path(temp).rename(output)


def import_training(archive):
    """Берёт из архива только учебные тексты, фото и их разметку."""
    if not TEXTS.exists():
        with zipfile.ZipFile(archive) as source:
            data = source.read("data/raw/cedr-m7/train.csv")
        TEXTS.parent.mkdir(parents=True, exist_ok=True)
        TEXTS.write_bytes(data)
    if not PHOTOS.exists():
        extract_train(archive, PHOTOS)


def main():
    """Выбирает загрузку данных из архива или сбор новых отзывов."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--archive", type=Path, help="Путь к архиву исходных данных")
    group.add_argument("--reviews", type=int, help="Сколько новых отзывов собрать")
    parser.add_argument("--pages", type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    if args.archive:
        import_training(args.archive)
    elif args.reviews > 0:
        print(collect(args.reviews, args.pages))
    else:
        parser.error("Укажите положительное число отзывов")


if __name__ == "__main__":
    main()
