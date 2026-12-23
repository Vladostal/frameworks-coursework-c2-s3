"""Разметка ям, отбор кадров и свёрточный детектор."""

import hashlib
import json
import math
import random
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from common import (
    FOLDS,
    IMAGE_SPLIT,
    MANUAL_PHOTOS,
    PHOTOS,
    SEED,
    SYNTH_IMAGES,
    check_version,
    read_rows,
)
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset

METHODS = ("polygon_copy_paste_aug", "sdxl_inpainting")
MIN_EDGE = 0.015
MIN_AREA = 0.001
MANIFEST = SYNTH_IMAGES / "manifest.csv"
BLOCKED = {"test", "valid", "reserve", "reserved", "holdout", "резерв", "тест"}
FOLD_NAMES = {f"fold{i}" for i in FOLDS}


class Reject(Exception):
    """Сообщает причину отбраковки снимка."""

    def __init__(self, reason, generated=False):
        """Запоминает причину отказа и факт создания кадра."""
        super().__init__(reason)
        self.generated = generated


@dataclass(frozen=True)
class Source:
    """Хранит пути к фото и разметке и номер разбиения."""

    file: Path
    label: Path
    name: str
    fold: str


def membership(row):
    """Возвращает номер разрешённой части выборки."""
    values = {
        row.get(key, "").lower().strip() for key in ("fold", "split", "subset", "partition")
    }
    if values & BLOCKED:
        return None
    fold = row.get("fold", "")
    if fold in {"1", "2", "3", "4", "5"}:
        values.add("fold" + fold)
    known = values & FOLD_NAMES
    return next(iter(known)) if len(known) == 1 else None


def label_path(image):
    """Находит файл разметки по имени фотографии."""
    return image.parent.parent / "labels" / image.with_suffix(".txt").name


def photo_rows():
    """Читает общую таблицу групп, сцен и разбиений."""
    check_version(
        IMAGE_SPLIT, "a40e794f53fdbf50abaaeb095b56ed1ee5197f6d2ef98436f90dcd5089df7d80"
    )
    rows = read_rows(IMAGE_SPLIT)
    for row in rows:
        path = Path(row["file"])
        if membership(row) is None or path.parent != Path("train/images"):
            raise ValueError(f"Недопустимый путь к фото {path}")
    return rows


def read_sources(rows, image_root=PHOTOS):
    """Выбирает разрешённые фото и проверяет наличие их разметки."""
    result = []
    blocked = {r["group_id"] for r in rows if not membership(r) and r.get("group_id")}
    for row in rows:
        fold = membership(row)
        if not fold or row.get("group_id") in blocked:
            continue
        path = (image_root / row["file"]).resolve()
        label = label_path(path).resolve()
        for file in (path, label):
            if not file.is_relative_to(image_root.resolve()) or BLOCKED.intersection(
                file.parts
            ):
                raise ValueError(f"Путь за пределами выборки {file}")
            if not file.is_file():
                raise FileNotFoundError(file)
        result.append(Source(path, label, row["file"], fold))
    return result


def original_selection():
    """Выбирает по одному исходнику из каждой группы для синтеза."""
    rows = [r for r in photo_rows() if r["selected"] == "1"]
    if len({r["group_id"] for r in rows}) != len(rows) or len(rows) != 3000:
        raise ValueError("Нужно 3000 разных групп")
    return rows


def select_fold(rows, fold, count=3000):
    """Исключает из обучения группы и сцены проверочной части."""
    scenes = defaultdict(set)
    for row in rows:
        if row.get("scene"):
            scenes[row["group_id"]].add(row["scene"])
    validation = [row for row in rows if row["fold"] == f"fold{fold}"]
    blocked = {r["group_id"] for r in validation}
    forbidden = set().union(*(scenes[group] for group in blocked))
    choices = [
        row
        for row in rows
        if row["group_id"] not in blocked and scenes[row["group_id"]].isdisjoint(forbidden)
    ]
    rng = random.Random(SEED)
    rng.shuffle(choices)
    groups = {r["group_id"]: r for r in choices}
    chosen = {
        row["group_id"]: row
        for row in rows
        if row["selected"] == "1" and row["group_id"] in groups
    }
    remaining = sorted(groups.keys() - chosen.keys())
    for group in rng.sample(remaining, count - len(chosen)):
        chosen[group] = groups[group]
    return list(chosen.values()), validation


def synthetic_manifest():
    """Проверяет и читает список готовых кадров и их источников."""
    check_version(
        MANIFEST, "725e29df225bcb99735d2c6bf111e60ba84215ac69b1400a427944debd501e62"
    )
    return read_rows(MANIFEST)


def synthetic_pairs(manifest, allowed):
    """Проверяет, что фон и источник ямы входят в обучение."""
    pairs = []
    for row in manifest:
        if row["source_file"] not in allowed:
            continue
        if row["method"] not in METHODS:
            raise ValueError("Неизвестный способ генерации")
        if row["method"] == METHODS[0]:
            donor = json.loads(row["params"])["donor_file"]
            if donor not in allowed or donor == row["source_file"]:
                continue
        if Path(row["file"]).parent != Path("images"):
            raise ValueError("Недопустимый путь синтетического кадра")
        path = SYNTH_IMAGES / row["file"]
        pairs.append((path, label_path(path)))
    return pairs


def manual_archive():
    """Проверяет и открывает архив ручной разметки."""
    check_version(
        MANUAL_PHOTOS, "8b4e4a09106ea37c2ee891f7d8ef5c18a52f4040c77ed924b89a7b348d3623ce"
    )
    return zipfile.ZipFile(MANUAL_PHOTOS)


def manual_images(archive):
    """Выбирает только фотографии из архива ручной разметки."""
    for name in sorted(archive.namelist()):
        path = Path(name)
        if path.parent == Path("potholes_manual/images") and path.suffix == ".jpg":
            yield path


def manual_pairs(folder):
    """Извлекает фото с ручными рамками и исключает пустую разметку и повторы."""
    index = ImageIndex()
    pairs = []
    with manual_archive() as archive:
        for path in manual_images(archive):
            label = f"potholes_manual/labels/andrey/{path.stem}.txt"
            if not archive.read(label).strip():
                continue
            image_file = Path(archive.extract(path.as_posix(), folder))
            with Image.open(image_file) as image:
                rgb = image.convert("RGB")
            if index.reason(rgb):
                continue
            index.add(rgb)
            pairs.append((image_file, Path(archive.extract(label, folder))))
    if len(pairs) != 99:
        raise ValueError("Проверьте число ручных фото с рамками")
    return pairs


def check_box(box):
    """Проверяет размер рамки и её положение внутри кадра."""
    x1, y1, x2, y2 = box
    if not all(math.isfinite(v) for v in box) or not (
        0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1
    ):
        raise Reject("box_outside_frame_or_invalid")
    if x2 - x1 < MIN_EDGE or y2 - y1 < MIN_EDGE or (x2 - x1) * (y2 - y1) < MIN_AREA:
        raise Reject("box_too_small")


def read_label(path, strict=True):
    """Читает рамки и строит прямоугольники вокруг контуров."""
    return parse_label(path.read_text(encoding="utf-8-sig"), strict)


def parse_label(text, strict):
    """Превращает строки разметки в рамки и контуры."""
    boxes = []
    polygons = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        cls = int(fields[0])
        coords = list(map(float, fields[1:]))
        if cls != 0:
            raise Reject("unexpected_class")
        if len(coords) == 4:
            x, y, w, h = coords
            box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in coords):
                raise Reject("polygon_outside_frame_or_invalid")
            points = list(zip(coords[::2], coords[1::2]))
            xs, ys = zip(*points)
            box = (min(xs), min(ys), max(xs), max(ys))
            polygons.append(points)
        else:
            raise Reject("malformed_annotation")
        if strict:
            check_box(box)
        else:
            if not all(math.isfinite(v) and -1e-5 <= v <= 1.00001 for v in box):
                raise ValueError("Рамка выходит за границу фото")
            box = tuple(min(1.0, max(0.0, value)) for value in box)
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError("Пустая рамка")
        boxes.append(box)
    return boxes, polygons


def dhash(image):
    """Кодирует различия яркости соседних пикселей."""
    arr = np.asarray(
        image.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16
    )
    return int(
        "".join("1" if x else "0" for x in (arr[:, 1:] > arr[:, :-1]).reshape(-1)), 2
    )


def pixelhash(image):
    """Считает отпечаток изображения для поиска точных копий."""
    return hashlib.sha256(image.tobytes()).hexdigest()


def thumbnail(image):
    """Уменьшает изображение и переводит его в оттенки серого."""
    return np.asarray(
        image.convert("L").resize((96, 96), Image.Resampling.LANCZOS), dtype=np.uint8
    )


class ImageIndex:
    """Ищет повторные и отражённые кадры."""

    def __init__(self):
        """Готовит хранилище для поиска копий фотографий."""
        self.exact = set()
        self.hashes = []
        self.thumbs = []

    def add(self, image):
        """Добавляет отпечатки кадра и его отражения."""
        self.exact.add(pixelhash(image))
        for variant in (image, ImageOps.mirror(image)):
            self.hashes.append(dhash(variant))
            self.thumbs.append(thumbnail(variant))

    def reason(self, image):
        """Ищет точные и почти одинаковые кадры."""
        if pixelhash(image) in self.exact:
            return "duplicate_exact"
        h = dhash(image)
        thumb = thumbnail(image).astype(np.int16)
        for other, t in zip(self.hashes, self.thumbs):
            if (h ^ other).bit_count() <= 2:
                diff = np.abs(thumb - t.astype(np.int16))
                # Небольшие изменения внутри ямы могут дать тот же отпечаток.
                if diff.mean() <= 1.5 and np.percentile(diff, 99) <= 7:
                    return "duplicate_perceptual"
        return None


SIZE = 192
STRIDE = 4
GRID = SIZE // STRIDE


def local_device():
    """Выбирает графический процессор Mac или основной процессор."""
    return "mps" if torch.backends.mps.is_available() else "cpu"


def conv(in_channels, out_channels, stride=1, dilation=1):
    """Создаёт слой для поиска местных признаков изображения."""
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            3,
            stride,
            dilation,
            dilation=dilation,
            bias=False,
        ),
        nn.GroupNorm(4, out_channels),
        nn.SiLU(),
    )


class CenterDetector(nn.Module):
    """Определяет центры и границы ям на фото."""

    def __init__(self):
        """Создаёт слои для поиска центров и размеров ям."""
        super().__init__()
        self.features = nn.Sequential(
            conv(3, 16, 2),
            conv(16, 24, 2),
            conv(24, 32),
            conv(32, 32, dilation=2),
            conv(32, 32, dilation=4),
            conv(32, 32, dilation=8),
        )
        self.heat = nn.Conv2d(32, 1, 1)
        self.geometry = nn.Conv2d(32, 4, 1)
        with torch.no_grad():
            self.heat.bias.fill_(-2.2)
            self.geometry.bias[:2].fill_(2.0)

    def forward(self, image):
        """Возвращает карту центров и параметры рамок."""
        features = self.features(image)
        return self.heat(features), self.geometry(features)


def load_examples(paths, encode):
    """Готовит кадры и рамки для обучения или оценки."""
    images, boxes_per_image, heatmaps, geometry, centers = [], [], [], [], []
    axis = np.arange(GRID)
    for image, label in paths:
        boxes, _ = read_label(label, strict=False)
        boxes_per_image.append(np.asarray(boxes, dtype=np.float32).reshape(-1, 4))
        with Image.open(image) as source:
            pixels = np.array(
                source.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
            )
        images.append(torch.from_numpy(pixels).permute(2, 0, 1))
        if not encode:
            continue
        heat = np.zeros((1, GRID, GRID), dtype=np.float32)
        target = np.zeros((4, GRID, GRID), dtype=np.float32)
        area = np.zeros((GRID, GRID), dtype=np.float32)
        for left, top, right, bottom in boxes:
            x, y = (left + right) * GRID / 2, (top + bottom) * GRID / 2
            i, j = int(x), int(y)
            width, height = (right - left) * GRID, (bottom - top) * GRID
            sigma = max(0.65, min(width, height) / 5)
            gaussian = np.exp(
                -((axis[None, :] - i) ** 2 + (axis[:, None] - j) ** 2) / (2 * sigma**2)
            )
            np.maximum(heat[0], gaussian, out=heat[0])
            if width * height > area[j, i]:
                area[j, i] = width * height
                target[:, j, i] = np.log(width), np.log(height), x - i, y - j
        heatmaps.append(torch.from_numpy(heat))
        geometry.append(torch.from_numpy(target))
        centers.append(torch.from_numpy(area > 0))
    views = torch.stack(images)
    if not encode:
        return views, boxes_per_image
    return TensorDataset(
        views, torch.stack(heatmaps), torch.stack(geometry), torch.stack(centers)
    )


def objective(logits, prediction, heat, target, center):
    """Считает ошибку поиска центров и размеров ям."""
    probability = logits.sigmoid().clamp(1e-5, 1 - 1e-5)
    positive = heat.eq(1)
    focal = -(
        positive * (1 - probability).square() * probability.log()
        + (~positive) * (1 - heat).pow(4) * probability.square() * (1 - probability).log()
    )
    count = center.sum().clamp(min=1)
    size = F.smooth_l1_loss(prediction[:, :2], target[:, :2], reduction="none")
    offset = F.smooth_l1_loss(prediction[:, 2:].sigmoid(), target[:, 2:], reduction="none")
    return (focal.sum() + ((size + offset) * center[:, None]).sum()) / count


def iou(box, others):
    """Делит площадь пересечения рамок на площадь их объединения."""
    low = np.maximum(box[..., :2], others[..., :2])
    high = np.minimum(box[..., 2:], others[..., 2:])
    overlap = np.maximum(0, high - low).prod(axis=-1)
    first = (box[..., 2:] - box[..., :2]).prod(axis=-1)
    second = (others[..., 2:] - others[..., :2]).prod(axis=-1)
    return overlap / np.maximum(first + second - overlap, 1e-10)


def decode(logits, geometry):
    """Собирает рамки из ответов сети и убирает повторы."""
    heat = logits.sigmoid()
    heat = (heat * heat.eq(F.max_pool2d(heat, 3, 1, 1))).flatten(1)
    scores, indices = heat.topk(60, dim=1)
    detections = []
    for image, cells in enumerate(indices):
        y, x = cells // GRID, cells % GRID
        params = geometry[image, :, y, x].T
        centers = torch.stack((x, y), dim=1) + params[:, 2:].sigmoid()
        half_size = params[:, :2].clamp(-5, np.log(GRID * 2)).exp() / 2
        boxes = (
            (torch.cat((centers - half_size, centers + half_size), dim=1) / GRID)
            .clamp(0, 1)
            .numpy()
        )
        # Рамки уже упорядочены от большей оценки к меньшей.
        chosen = []
        overlaps = iou(boxes[:, None], boxes) > 0.5
        keep = scores[image].numpy() > 0.001
        for candidate in np.flatnonzero(keep):
            if keep[candidate]:
                chosen.append(candidate)
                keep[overlaps[candidate]] = False
        detections.append((scores[image].numpy()[chosen], boxes[chosen]))
    return detections


def correct_detections(scores, boxes, truth, thresholds):
    """Сопоставляет рамки одного кадра с разметкой при разных порогах."""
    correct = np.zeros((len(scores), len(thresholds)), dtype=bool)
    if not len(truth):
        return correct
    overlap = iou(boxes[:, None], truth)
    order = np.argsort(-scores, kind="stable")
    for column, threshold in enumerate(thresholds):
        available = overlap.copy()
        for row in order:
            best = available[row].argmax()
            if available[row, best] >= threshold:
                correct[row, column] = True
                available[:, best] = 0
    return correct


def average_precision(correct, total):
    """Усредняет лучшую точность на 101 уровне полноты."""
    if not len(correct) or not total:
        return 0.0
    hits = np.cumsum(correct)
    recall = hits / total
    precision = hits / np.arange(1, len(hits) + 1)
    best = np.maximum.accumulate(precision[::-1])[::-1]
    positions = np.searchsorted(recall, np.linspace(0, 1, 101))
    return float(np.append(best, 0.0)[positions].mean())


def detection_scores(predictions, truth, thresholds):
    """Считает среднюю точность по всем снимкам для каждого порога."""
    scores, matches = [], []
    for (confidence, boxes), labels in zip(predictions, truth, strict=True):
        scores.extend(confidence)
        matches.append(correct_detections(confidence, boxes, labels, thresholds))
    if not scores:
        return [0.0] * len(thresholds)
    order = np.argsort(-np.asarray(scores), kind="stable")
    ranked = np.concatenate(matches)[order]
    total = sum(len(labels) for labels in truth)
    return [average_precision(column, total) for column in ranked.T]


def matched_boxes(first, second):
    """Считает пары рамок с перекрытием хотя бы наполовину."""
    other = np.asarray(second).reshape(-1, 4)
    pairs = [
        (value, left, right)
        for left, box in enumerate(first)
        for right, value in enumerate(iou(np.asarray(box), other))
        if value >= 0.5
    ]
    used_left, used_right = set(), set()
    for _, left, right in sorted(pairs, reverse=True):
        if left not in used_left and right not in used_right:
            used_left.add(left)
            used_right.add(right)
    return len(used_left)


def annotation_counts():
    """Сопоставляет рамки двух участников на каждом снимке."""
    with manual_archive() as archive:
        for path in manual_images(archive):
            boxes = []
            for person in ("andrey", "vlad"):
                label = f"potholes_manual/labels/{person}/{path.stem}.txt"
                text = archive.read(label).decode("utf-8-sig")
                bounds, _ = parse_label(text, strict=False)
                boxes.append(bounds)
            first, second = boxes
            yield len(first), len(second), matched_boxes(first, second)
