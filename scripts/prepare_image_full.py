#!/usr/bin/env python3
"""Prepare the fixed 3,000-photo train split and validate synthetic provenance."""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from synth_images import METHODS, ROOT, read_sources

COUNT = 3000
FULL_SPLITS = ROOT / 'splits/potholes.csv'
FULL_IMAGES = ROOT / 'data/raw/potholes'
TRAIN_SPLITS = ROOT / 'splits/potholes-training-3000.csv'
SYNTHETIC = ROOT / 'data/synth/images'
VALIDATION_FOLD = 'fold1'


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def originals(split_path=FULL_SPLITS, image_root=FULL_IMAGES, train_path=TRAIN_SPLITS,
              count=COUNT, seed=42):
    sources = {source.name: source for source in read_sources(split_path, image_root)}
    metadata = {row['file']: row for row in rows(split_path) if row['file'] in sources}
    if any(not row.get('group_id') for row in metadata.values()):
        raise ValueError('The split manifest must contain group_id from prepare_pothole_folds.py')
    validation = [source for source in sources.values() if source.fold == VALIDATION_FOLD]
    if not validation:
        raise ValueError(f'No validation sources in {VALIDATION_FOLD}')
    validation_groups = {metadata[source.name]['group_id'] for source in validation}
    candidates = sorted((source for source in sources.values()
                         if source.fold != VALIDATION_FOLD
                         and metadata[source.name]['group_id'] not in validation_groups),
                        key=lambda source: source.name)
    # Select one file per original, including any mirrored Roboflow variants.
    rng = random.Random(seed)
    rng.shuffle(candidates)
    by_group = {metadata[item.name]['group_id']: item for item in candidates}
    candidates = list(by_group.values())
    if len(candidates) < count:
        raise ValueError(f'Only {len(candidates)} eligible originals for {count} training photos')
    selected = rng.sample(candidates, count)
    train_path.parent.mkdir(parents=True, exist_ok=True)
    with train_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['file', 'label_path', 'fold', 'group_id'])
        writer.writeheader()
        for source in sorted(selected, key=lambda source: source.name):
            writer.writerow(dict(file=source.name, label_path=source.label.resolve().relative_to(image_root.resolve()).as_posix(),
                                 fold=source.fold, group_id=metadata[source.name]['group_id']))
    return selected, validation


def synthetic_pairs(directory, selected, count=COUNT, min_sdxl=300, max_sdxl=500):
    allowed = {source.name: source.fold for source in selected}
    records = rows(directory / 'manifest.csv')
    if len(records) != count:
        raise ValueError(f'Expected {count} synthetic training photos, found {len(records)}')
    methods = Counter(row['method'] for row in records)
    if set(methods) != set(METHODS) or not min_sdxl <= methods[METHODS[1]] <= max_sdxl:
        raise ValueError(f'Unsupported method counts for full training: {dict(methods)}')
    paths = []
    seen = set()
    for row in records:
        base = row['source_file']
        params = json.loads(row['params'])
        if base not in allowed or params.get('base_fold') != allowed[base]:
            raise ValueError(f'Synthetic base is outside the selected train: {base}')
        if row['method'] == METHODS[0]:
            donor = params.get('donor_file')
            if donor == base or donor not in allowed or params.get('donor_fold') != allowed[donor]:
                raise ValueError(f'Synthetic donor is outside the selected train or invalid: {donor}')
        image = directory / row['file']
        label = directory / 'labels' / image.with_suffix('.txt').name
        if image.parent != directory / 'images' or image.is_symlink() or label.is_symlink():
            raise ValueError(f'Invalid synthetic path: {image}')
        if image in seen or not image.is_file() or not label.is_file():
            raise ValueError(f'Duplicate or missing synthetic pair: {image}')
        seen.add(image)
        paths.append((image, label))
    return paths, dict(methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-synthetic', action='store_true')
    args = parser.parse_args()
    try:
        selected, validation = originals()
        print(f'{len(selected)} original training photos and {len(validation)} validation photos')
        if args.check_synthetic:
            pairs, methods = synthetic_pairs(SYNTHETIC, selected)
            print(f'{len(pairs)} synthetic training photos, methods: {methods}')
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Full image training blocked: {error}\n')


if __name__ == '__main__':
    main()
