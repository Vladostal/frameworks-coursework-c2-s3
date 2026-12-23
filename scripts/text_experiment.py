"""Подбор равных выборок и проверка предсказаний для каждой эмоции."""

import random
from collections import defaultdict
from itertools import zip_longest

import numpy as np
from common import SEED
from sklearn.metrics import f1_score, multilabel_confusion_matrix

SAMPLE_SEEDS = range(SEED, SEED + 3)


def single_labels(rows, rng):
    """Группирует тексты с одной эмоцией и перемешивает каждую группу."""
    groups = defaultdict(list)
    for row in rows:
        if ";" not in row["labels"]:
            groups[row["labels"]].append(row)
    for group in groups.values():
        rng.shuffle(group)
    return groups


def equal_samples(manual, synthetic, seed, size=150):
    """Подбирает пары с одной меткой и берёт один пересказ на исходник."""
    rng = random.Random(seed)
    reviews = single_labels(manual, rng)
    sources = defaultdict(list)
    for row in synthetic:
        sources[row["source_id"]].append(row)
    rewrites = single_labels((rng.choice(group) for group in sources.values()), rng)

    # Берём по паре на эмоцию за круг, пока у обеих сторон есть примеры.
    labels = sorted(reviews.keys() & rewrites.keys())
    pairs = [zip(reviews[label], rewrites[label]) for label in labels]
    left, right = [], []
    for turn in zip_longest(*pairs):
        for pair in turn:
            if pair is None:
                continue
            left.append(pair[0])
            right.append(pair[1])
            if len(left) == size:
                return left, right
    raise ValueError(f"Доступно {len(left)} пар текстов, требуется {size}")


def training_sets(variants):
    """Готовит доли исходной части, полные наборы и равные добавки."""
    base = variants["base"]
    shuffled = base.copy()
    random.Random(SEED).shuffle(shuffled)
    for share in (0.25, 0.5, 0.75):
        yield "base", SEED, share, shuffled[: round(len(base) * share)]
    for name, rows in variants.items():
        yield name, SEED, 1.0, rows

    manual = variants["manual"][len(base) :]
    synthetic = variants["synthetic"][len(base) :]
    for seed in SAMPLE_SEEDS:
        left, right = equal_samples(manual, synthetic, seed)
        yield "manual_150", seed, 1.0, base + left
        yield "synthetic_150", seed, 1.0, base + right


def select_labels(scores):
    """Выбирает все положительные оценки или одну наибольшую."""
    predicted = scores > 0
    missing = np.flatnonzero(~predicted.any(axis=1))
    predicted[missing, scores[missing].argmax(axis=1)] = True
    return predicted


def disgust_answers(fold, variant, rows, labels, scores):
    """Показывает, какие эмоции модель выбрала для фраз с отвращением."""
    column = list(labels).index("disgust")
    for row, values, selected in zip(rows, scores, select_labels(scores)):
        if "disgust" not in row["labels"].split(";"):
            continue
        yield {
            "fold": fold,
            "variant": variant,
            "id": row["id"],
            "expected": row["labels"],
            "predicted": ";".join(name for name, take in zip(labels, selected) if take),
            "disgust_score": round(float(values[column]), 6),
        }


def quality(truth, scores):
    """Считает ошибки по меткам и средний квадрат нехватки отступа без весов."""
    predicted = select_labels(scores)
    margin = (2.0 * truth - 1) * scores
    return predicted, {
        "score": f1_score(truth, predicted, average="macro", zero_division=0),
        "loss": np.square(np.maximum(0, 1 - margin)).mean(),
        "inside": np.count_nonzero((margin > 0) & (margin < 1)),
        "sign_errors": np.count_nonzero((scores > 0) != truth),
        "errors": np.count_nonzero(predicted != truth),
    }


def coverage(vectorizer, texts):
    """Считает долю слов и пар слов из проверки, известных по обучению."""
    analyze = vectorizer.build_analyzer()
    total, known = [0, 0], [0, 0]
    for text in texts:
        for term in analyze(text):
            index = int(" " in term)
            total[index] += 1
            known[index] += term in vectorizer.vocabulary_
    return tuple(count / max(n, 1) for count, n in zip(known, total))


def class_scores(key, labels, training, base_size, truth, predicted):
    """Считает примеры, верные ответы, ложные срабатывания и пропуски по эмоциям."""
    matrices = multilabel_confusion_matrix(truth, predicted)
    for i, label in enumerate(labels):
        _, fp, fn, tp = matrices[i].ravel()
        yield {
            **key,
            "label": label,
            "train_count": training[:, i].sum(),
            "added": training[base_size:, i].sum(),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        }
