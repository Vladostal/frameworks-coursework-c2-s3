"""Пути, настройки и чтение данных курсовой."""

import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
DRIVE = RAW / "google-drive"
RESULTS = ROOT / "docs/results"
SPLITS = ROOT / "splits"
PHOTOS = RAW / "potholes"
TEXTS = RAW / "cedr-m7/train.csv"
IMAGE_SPLIT = SPLITS / "potholes.csv"
TEXT_SPLIT = SPLITS / "text.csv"
REVIEWS = DRIVE / "text_razmet.xlsx"
MANUAL_PHOTOS = DRIVE / "yami_razmet.zip"
SYNTH_TEXT = DATA / "synth/text"
SYNTH_IMAGES = DATA / "synth/images"
SEED = 42
FOLDS = range(1, 6)
VARIANTS = {
    "base": "Исходные",
    "manual": "С ручными",
    "synthetic": "С синтетикой",
    "combined": "Оба способа",
}
NOISE = 0.05


def read_rows(path):
    """Читает таблицу в список строк с названиями столбцов."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, fields, rows):
    """Заменяет таблицу после полной записи всех строк."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_json(path, data):
    """Сохраняет значения и их названия в текстовом файле."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def check_version(path, *expected):
    """Сверяет содержимое файла с разрешёнными версиями."""
    content = path.read_bytes()
    if path.suffix == ".csv":
        content = content.replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() not in expected:
        raise ValueError(f"Изменилась версия файла {path.name}")


def new_folder(task):
    """Создаёт отдельную папку для нового расчёта."""
    parent = DATA / "runs"
    parent.mkdir(exist_ok=True, parents=True)
    return Path(tempfile.mkdtemp(prefix=task + "_", dir=parent))


def peak_memory():
    """Возвращает наибольший объём памяти процесса в байтах."""
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def datasets(base, manual, synthetic):
    """Собирает четыре набора примеров для сравнения."""
    return {
        "base": base,
        "manual": base + manual,
        "synthetic": base + synthetic,
        "combined": base + manual + synthetic,
    }
