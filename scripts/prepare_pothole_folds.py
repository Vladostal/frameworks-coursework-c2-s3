#!/usr/bin/env python3
"""Build five reproducible folds from the train directory of a Roboflow export."""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps


def fingerprint(path):
    with Image.open(path) as source:
        thumbnail = ImageOps.exif_transpose(source).convert('RGB').resize(
            (32, 32), Image.Resampling.BOX
        )
    return min(thumbnail.tobytes(), ImageOps.mirror(thumbnail).tobytes())


def build_folds(dataset_root, output, source, seed):
    train = dataset_root / 'train'
    images_dir = train / 'images'
    labels_dir = train / 'labels'
    if train.is_symlink() or images_dir.is_symlink() or labels_dir.is_symlink():
        raise ValueError('Expected physical train directories in the Roboflow export')
    images = sorted(
        path for path in images_dir.iterdir()
        if path.suffix.lower() in {'.jpg', '.jpeg', '.png'}
    )
    if not images:
        raise ValueError('No images in train/images')

    parents = list(range(len(images)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    by_name = {}
    by_thumbnail = {}
    labels = []
    polygon_rows = 0
    paired_sha256 = hashlib.sha256()
    for index, image in enumerate(images):
        label = labels_dir / image.with_suffix('.txt').name
        if image.is_symlink() or label.is_symlink():
            raise ValueError(f'Symbolic links are unsupported in train: {image.name}')
        image_bytes = image.read_bytes()
        label_bytes = label.read_bytes()
        for path, data in ((image, image_bytes), (label, label_bytes)):
            paired_sha256.update(path.relative_to(dataset_root).as_posix().encode() + b'\0')
            paired_sha256.update(hashlib.sha256(data).digest())
        for line in label_bytes.decode('utf-8-sig').splitlines():
            fields = len(line.split())
            polygon_rows += fields >= 7 and fields % 2 == 1
        labels.append(label)
        original_name = image.stem.split('.rf.', 1)[0].casefold()
        thumbnail = fingerprint(image)
        for registry, key in ((by_name, original_name), (by_thumbnail, thumbnail)):
            first = registry.setdefault(key, index)
            parents[find(index)] = find(first)

    groups = defaultdict(list)
    for index in range(len(images)):
        groups[find(index)].append(index)
    if len(groups) < 5:
        raise ValueError('At least five independent groups are needed to make five folds')
    groups = list(groups.values())
    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)
    fold_sizes = [0] * 5
    rows = []
    for group in groups:
        fold_index = min(range(5), key=fold_sizes.__getitem__)
        fold_sizes[fold_index] += len(group)
        group_id = images[group[0]].stem
        for index in group:
            rows.append({
                'file': images[index].relative_to(dataset_root).as_posix(),
                'label_path': labels[index].relative_to(dataset_root).as_posix(),
                'fold': f'fold{fold_index + 1}',
                'group_id': group_id,
            })

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['file', 'label_path', 'fold', 'group_id'])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row['file']))
    report = {
        'source': source,
        'partition': 'train',
        'seed': seed,
        'images': len(images),
        'groups': len(groups),
        'polygon_rows': polygon_rows,
        'grouping': 'Roboflow original filename or identical 32x32 thumbnail, including horizontal mirrors',
        'fold_counts': {f'fold{i + 1}': size for i, size in enumerate(fold_sizes)},
        'train_files_sha256': paired_sha256.hexdigest(),
        'manifest_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    output.with_suffix('.manifest.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    report = build_folds(args.dataset_root, args.output, args.source, args.seed)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
