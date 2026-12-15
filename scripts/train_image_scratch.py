#!/usr/bin/env python3
"""Train a randomly initialized center-point pothole detector locally on the full dataset."""

import argparse
import hashlib
import math
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

import prepare_image_full as full_data
from synth_images import ROOT


def boxes_from_text(text):
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = map(float, line.split())
        bounds = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        if cls != 0 or w <= 0 or h <= 0 or not all(math.isfinite(v) and -.00001 <= v <= 1.00001 for v in bounds):
            raise ValueError(f'Invalid bounding box: {line}')
        boxes.append(tuple(max(0., min(1., v)) for v in bounds))
    return boxes


SIZE = 192
STRIDE = 4
GRID = SIZE // STRIDE


def conv(in_channels, out_channels, stride=1, dilation=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride, dilation,
                                   dilation=dilation, bias=False),
                         nn.GroupNorm(4, out_channels), nn.SiLU())


class CenterDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(conv(3, 16, 2), conv(16, 24, 2), conv(24, 32),
                                      conv(32, 32, dilation=2), conv(32, 32, dilation=4),
                                      conv(32, 32, dilation=8))
        self.heat = nn.Conv2d(32, 1, 1)
        self.geometry = nn.Conv2d(32, 4, 1)
        with torch.no_grad():
            self.heat.bias.fill_(-2.2)
            self.geometry.bias[:2].fill_(2.0)

    def forward(self, image):
        features = self.features(image)
        return self.heat(features), self.geometry(features)


def load_examples(paths, encode):
    images, boxes_per_image, heatmaps, geometry, centers = [], [], [], [], []
    axis = np.arange(GRID)
    for path in paths:
        if isinstance(path, tuple):
            image, label = path
        else:
            image = Path(path)
            label = image.parent.parent / 'labels' / image.with_suffix('.txt').name
        boxes = []
        for line in label.read_text(encoding='utf-8-sig').splitlines():
            fields = line.split()
            if not fields:
                continue
            if len(fields) == 5:
                boxes.extend(boxes_from_text(line))
                continue
            points = np.asarray(fields[1:], dtype=np.float64)
            if fields[0] != '0' or len(points) < 6 or len(points) % 2 or not np.all((0 <= points) & (points <= 1)):
                raise ValueError(f'Invalid polygon in {label}')
            points = points.reshape(-1, 2)
            low, high = points.min(axis=0), points.max(axis=0)
            if np.any(high <= low):
                raise ValueError(f'Degenerate polygon in {label}')
            boxes.append((*low, *high))
        boxes_per_image.append(np.asarray(boxes, dtype=np.float32).reshape(-1, 4))
        with Image.open(image) as source:
            pixels = np.array(source.convert('RGB').resize((SIZE, SIZE), Image.Resampling.BILINEAR))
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
            gaussian = np.exp(-((axis[None, :] - i) ** 2 + (axis[:, None] - j) ** 2) / (2 * sigma ** 2))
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
    return TensorDataset(views, torch.stack(heatmaps), torch.stack(geometry), torch.stack(centers))


def objective(logits, prediction, heat, target, center):
    probability = logits.sigmoid().clamp(1e-5, 1 - 1e-5)
    positive = heat.eq(1)
    focal = -(positive * (1 - probability).square() * probability.log()
              + (~positive) * (1 - heat).pow(4) * probability.square() * (1 - probability).log())
    count = center.sum().clamp(min=1)
    size = F.smooth_l1_loss(prediction[:, :2], target[:, :2], reduction='none')
    offset = F.smooth_l1_loss(prediction[:, 2:].sigmoid(), target[:, 2:], reduction='none')
    return (focal.sum() + ((size + offset) * center[:, None]).sum()) / count


def iou(box, others):
    low = np.maximum(box[:2], others[:, :2])
    high = np.minimum(box[2:], others[:, 2:])
    overlap = np.maximum(0, high - low).prod(axis=1)
    areas = (others[:, 2:] - others[:, :2]).prod(axis=1)
    return overlap / np.maximum((box[2:] - box[:2]).prod() + areas - overlap, 1e-10)


def decode(logits, geometry):
    heat = logits.sigmoid()
    heat = (heat * heat.eq(F.max_pool2d(heat, 3, 1, 1))).flatten(1)
    scores, indices = heat.topk(60, dim=1)
    detections = []
    for image, cells in enumerate(indices):
        y, x = cells // GRID, cells % GRID
        params = geometry[image, :, y, x].T
        centers = torch.stack((x, y), dim=1) + params[:, 2:].sigmoid()
        half_size = params[:, :2].clamp(-5, np.log(GRID * 2)).exp() / 2
        boxes = (torch.cat((centers - half_size, centers + half_size), dim=1) / GRID).clamp(0, 1).numpy()
        chosen = []
        for candidate in np.flatnonzero(scores[image].numpy() > .001):
            if not chosen or not (iou(boxes[candidate], boxes[chosen]) > .5).any():
                chosen.append(candidate)
        detections.append((scores[image].numpy()[chosen], boxes[chosen]))
    return detections


def average_precision(predictions, truth, threshold):
    ranked = [(float(score), image, box) for image, (scores, boxes) in enumerate(predictions)
              for score, box in zip(scores, boxes)]
    ranked.sort(key=lambda item: -item[0])
    matches = [np.zeros(len(boxes), dtype=bool) for boxes in truth]
    true_positive = []
    for _, image, box in ranked:
        available = np.flatnonzero(~matches[image])
        overlap = iou(box, truth[image][available])
        success = len(overlap) > 0 and overlap.max() >= threshold
        if success:
            matches[image][available[overlap.argmax()]] = True
        true_positive.append(success)
    if not true_positive:
        return 0.
    tp = np.cumsum(true_positive)
    recall = tp / sum(len(boxes) for boxes in truth)
    precision = tp / np.arange(1, len(tp) + 1)
    return float(np.mean([precision[recall >= level].max(initial=0.) for level in np.linspace(0, 1, 101)]))


def manual_pairs(excluded):
    from synth_images import ImageIndex
    root = ROOT / 'data/raw/google-drive/potholes_manual'
    index = ImageIndex()
    pairs = []
    skipped = {}
    for image in sorted((root / 'images').glob('*.jpg')):
        label = root / 'labels/andrey' / (image.stem + '.txt')
        if not boxes_from_text(label.read_text(encoding='utf-8-sig')):
            skipped[image.name] = 'empty'
            continue
        with Image.open(image) as f:
            rgb = f.convert('RGB')
        if index.reason(rgb):
            skipped[image.name] = 'duplicate'
            continue
        index.add(rgb)
        pairs.append((image, label))
    if not pairs:
        raise ValueError('Missing manual photos')
    for image, _ in excluded:
        with Image.open(image) as f:
            if index.reason(f.convert('RGB')):
                raise ValueError(f'Manual overlap with {image}')
    return pairs, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=18)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--full', action='store_true', required=True, help='Train on 3,000 originals and 3,000 synthetic photos')
    parser.add_argument('--compare', action='store_true', help='Add controls for the existing full experiment')
    parser.add_argument('--device', choices=('cpu', 'mps'), default='cpu',
                        help='Local processor or Apple GPU')
    args = parser.parse_args()
    if args.compare and not args.full:
        parser.error('--compare requires --full')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('Apple GPU unavailable in this environment')
    device = torch.device(args.device)
    if args.epochs < 1:
        parser.error('Epochs must be positive')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    torch.use_deterministic_algorithms(True)
    try:
        selected, holdout = full_data.originals()
        augmentation, methods = full_data.synthetic_pairs(full_data.SYNTHETIC, selected)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Full image training blocked: {error}\n')
    output = ROOT / 'data/experiments/images_full_scratch'
    fold_manifest = full_data.FULL_SPLITS
    validation = [(item.file, item.label) for item in holdout]
    train_paths = {'full': [(item.file, item.label) for item in selected] + augmentation}
    provenance = dict(original_images=len(selected), synthetic_images=len(augmentation),
                      synthetic_methods=methods, validation_fold=full_data.VALIDATION_FOLD,
                      train_split_sha256=hashlib.sha256(full_data.TRAIN_SPLITS.read_bytes()).hexdigest(),
                      synthetic_manifest_sha256=hashlib.sha256((full_data.SYNTHETIC / 'manifest.csv').read_bytes()).hexdigest())
    if args.compare:
        original = [(item.file, item.label) for item in selected]
        manual, skipped = manual_pairs(validation + original + augmentation)
        baseline_run = json.loads((output / 'metrics.json').read_text())
        for key, value in dict(seed=args.seed, device=args.device, epochs=args.epochs,
                               fold_manifest_sha256=hashlib.sha256(fold_manifest.read_bytes()).hexdigest(),
                               **provenance).items():
            if baseline_run[key] != value:
                raise ValueError(f'Different settings for synthetic run: {key}')
        output = ROOT / 'data/experiments/images_controls'
        provenance.update(manual_files=[i.name for i,_ in manual], skipped=skipped)
        train_paths = {'base':original, 'manual':original + manual, 'combined':original + manual + augmentation}
        print('Manual photos:', len(manual), 'skipped:', skipped, flush=True)
    for paths in train_paths.values():
        assert len(paths) == len(set(paths)) and not (set(paths) & set(validation))
    output.mkdir(parents=True, exist_ok=True)
    val_images, truth = load_examples(validation, encode=False)
    torch.manual_seed(args.seed)
    initial = CenterDetector().state_dict()
    report = dict(device=args.device, seed=args.seed, epochs=args.epochs, input_size=SIZE, pretrained=False,
                  parameters=sum(p.numel() for p in initial.values()), torch=torch.__version__,
                  validation_images=len(validation), validation_boxes=sum(map(len, truth)),
                  fold_manifest_sha256=hashlib.sha256(fold_manifest.read_bytes()).hexdigest(),
                  variants={}, **provenance)
    for name, paths in train_paths.items():
        data = load_examples(paths, encode=True)
        loader = DataLoader(data, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(args.seed))
        detector = CenterDetector()
        detector.load_state_dict(initial)
        detector.to(device)
        optimizer = torch.optim.AdamW(detector.parameters(), lr=.001, weight_decay=.0001)
        start = perf_counter()
        losses = []
        for epoch in range(args.epochs):
            detector.train()
            total = 0.
            for images, heat, target, center in loader:
                optimizer.zero_grad(set_to_none=True)
                images, heat, target, center = (t.to(device) for t in (images, heat, target, center))
                prediction = detector(images.float() / 255)
                loss = objective(*prediction, heat, target, center)
                loss.backward()
                optimizer.step()
                total += loss.item()
            losses.append(total / len(loader))
            if not np.isfinite(losses[-1]):
                raise FloatingPointError('Non-finite training loss')
            print(f'{name} {epoch + 1}/{args.epochs} loss={total / len(loader):.4f}', flush=True)
        detector.cpu().eval()
        predicted = []
        with torch.no_grad():
            for images in val_images.split(8):
                predicted.extend(decode(*detector(images.float() / 255)))
        ap = [average_precision(predicted, truth, t) for t in np.linspace(.5, .95, 10)]
        report['variants'][name] = dict(losses=losses, train_images=len(data), ap50=ap[0], ap50_95=float(np.mean(ap)),
                                       seconds=round(perf_counter()-start, 2))
        torch.save({'state_dict': detector.state_dict(), 'input_size': SIZE}, output / f'{name}.pt')
        (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(name, report['variants'][name], flush=True)


if __name__ == '__main__':
    main()
