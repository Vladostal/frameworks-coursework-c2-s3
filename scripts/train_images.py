"""Обучение детектора ям с нуля и проверка устойчивости к шуму."""

import math
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from common import (
    FOLDS,
    NOISE,
    PHOTOS,
    SEED,
    datasets,
    peak_memory,
)
from image_utils import (
    SIZE,
    CenterDetector,
    average_precision,
    decode,
    label_path,
    load_examples,
    local_device,
    manual_pairs,
    objective,
    photo_rows,
    select_fold,
    synthetic_manifest,
    synthetic_pairs,
)
from torch.utils.data import DataLoader

BATCH = 8
EPOCHS = 18


def pairs(rows):
    """Соединяет каждый исходный кадр с его разметкой."""
    images = [PHOTOS / row["file"] for row in rows]
    return [(image, label_path(image)) for image in images]


def image_folds(manual):
    """Собирает четыре варианта обучения с общей проверочной выборкой."""
    rows = photo_rows()
    manifest = synthetic_manifest()
    for fold in FOLDS:
        base, validation = select_fold(rows, fold)
        allowed = {row["file"] for row in base}
        synthetic = synthetic_pairs(manifest, allowed)
        variants = datasets(pairs(base), manual, synthetic)
        check = pairs(validation)
        combined = variants["combined"]
        if len(set(combined)) != len(combined) or set(combined).intersection(check):
            raise ValueError("Проверьте повторы и пересечения выборок")
        yield fold, variants, check


@torch.no_grad()
def score(model, images, truth, sigma):
    """Считает среднюю точность при десяти порогах перекрытия рамок."""
    rng = torch.Generator().manual_seed(SEED)
    predictions = []
    for batch in images.split(BATCH):
        pixels = batch.float() / 255
        if sigma:
            noise = torch.randn(pixels.shape, generator=rng)
            pixels = (pixels + sigma * noise).clamp(0, 1)
        predictions.extend(decode(*model(pixels)))
    values = [
        average_precision(predictions, truth, threshold)
        for threshold in np.linspace(0.5, 0.95, 10)
    ]
    return values[0], float(np.mean(values))


def epoch_loss(model, loader, device, optimizer=None):
    """Считает ошибку за один проход и при обучении обновляет веса."""
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for batch in loader:
            images, heat, target, center = (item.to(device) for item in batch)
            if training:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(images.float() / 255)
            loss = objective(*prediction, heat, target, center)
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item()
    if not math.isfinite(total):
        raise FloatingPointError("Ошибка модели вышла за допустимый диапазон")
    return total / len(loader)


def fit_detector(paths, check, initial, device):
    """Обучает детектор и записывает две ошибки после каждой эпохи."""
    loader = DataLoader(
        load_examples(paths, encode=True),
        batch_size=BATCH,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    detector = CenterDetector()
    detector.load_state_dict(initial)
    detector.to(device)
    optimizer = torch.optim.AdamW(detector.parameters(), lr=0.001, weight_decay=0.0001)
    curve = []
    start = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        train = epoch_loss(detector, loader, device, optimizer)
        validation = epoch_loss(detector, check, device)
        curve.append({"epoch": epoch, "train": train, "validation128": validation})
    return detector.cpu().eval(), curve, perf_counter() - start


def train_images(output):
    """Обучает все варианты и сохраняет веса и кривые ошибок."""
    device = local_device()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    initial = CenterDetector().state_dict()
    records, curves = [], []
    with tempfile.TemporaryDirectory() as folder:
        manual = manual_pairs(Path(folder))
        for fold, variants, validation in image_folds(manual):
            images, truth = load_examples(validation, encode=False)
            check = DataLoader(
                load_examples(validation[:128], encode=True), batch_size=BATCH
            )
            for name, paths in variants.items():
                model, curve, elapsed = fit_detector(paths, check, initial, device)
                checkpoint = {"state_dict": model.state_dict(), "input_size": SIZE}
                torch.save(checkpoint, output / f"{fold}_{name}.pt")
                memory = peak_memory()
                clean, secondary = score(model, images, truth, 0)
                noisy, _ = score(model, images, truth, NOISE)
                records.append(
                    {
                        "task": "images",
                        "fold": fold,
                        "variant": name,
                        "train": len(paths),
                        "validation": len(validation),
                        "score": clean,
                        "secondary": secondary,
                        "noisy": noisy,
                        "seconds": elapsed,
                        "process_rss_bytes": memory,
                    }
                )
                curves.extend(dict(fold=fold, variant=name, **row) for row in curve)
                pd.DataFrame(curves).to_csv(output / "loss.csv", index=False)
                print(f"Разбиение {fold}, набор {name}, точность {clean:.2%}")
    return records, pd.DataFrame(curves)
