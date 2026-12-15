#!/usr/bin/env python3
"""Compare emotion classifiers on real, manually augmented and synthetic training data."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

from synth_text import LABELS, NearIndex, normalize, source_rows

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/raw/cedr-m7/train.csv'
MANUAL = ROOT / 'data/manual/text/dataset.csv'
SYNTH = ROOT / 'data/synth/text/synth.csv'
VARIANTS = {'base': 'Исходный train', 'manual': 'Train + ручные данные', 'synthetic': 'Train + синтетика', 'combined': 'Train + ручные данные + синтетика'}


def load_extra(path, original):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if 'label' in row:
            row['labels'] = row['label']
        if not row['text'].strip() or not set(row['labels'].split(';')) <= LABELS:
            raise ValueError(f'Invalid row in {path.name}')
        if path == SYNTH:
            parent = original.get(row['source_id'])
            if parent is None or set(parent['labels'].split(';')) != set(row['labels'].split(';')):
                raise ValueError(f'Invalid source or labels for synthetic row {row["id"]}')
    return rows


def labels_of(rows):
    return [row['labels'].split(';') for row in rows]


def model(seed):
    features = FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ('character', TfidfVectorizer(analyzer='char', ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
    ])
    classifier = OneVsRestClassifier(LinearSVC(C=1.0, class_weight='balanced', random_state=seed))
    return Pipeline([('features', features), ('classifier', classifier)])


def predict(pipeline, texts):
    scores = pipeline.decision_function(texts)
    predicted = scores > 0
    missing = np.flatnonzero(~predicted.any(axis=1))
    predicted[missing, scores[missing].argmax(axis=1)] = True
    return predicted


def run(seeds, out):
    original = source_rows(BASE)
    by_id = {row['id']: row for row in original}
    extras = {'manual': load_extra(MANUAL, by_id), 'synthetic': load_extra(SYNTH, by_id)}
    extras["combined"] = extras["manual"] + extras["synthetic"]
    encoder = MultiLabelBinarizer(classes=sorted(LABELS)).fit([[]])
    groups = [normalize(row['text']) for row in original]
    frequencies = Counter(label for labels in labels_of(original) for label in labels)
    strata = [min(labels, key=lambda x: (frequencies[x], x)) for labels in labels_of(original)]
    runs = []
    out.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        candidates, validation = next(splitter.split(original, strata, groups))
        validation_rows = [original[i] for i in validation]
        holdout = NearIndex()
        for row in validation_rows:
            holdout.add(normalize(row['text']))
        base_rows = [original[i] for i in candidates if not holdout.reason(groups[i])]
        used_ids = {row['id'] for row in base_rows}
        known = {normalize(row['text']) for row in base_rows}
        validation_texts = [row['text'] for row in validation_rows]
        truth = encoder.transform(labels_of(validation_rows))
        support = dict(zip(encoder.classes_, truth.sum(axis=0).tolist()))
        if any(count == 0 for count in support.values()):
            raise ValueError(f'Validation seed {seed} has a missing label')
        result = {
            'seed': seed,
            'validation_ids': [row['id'] for row in validation_rows],
            'base_train_ids': [row['id'] for row in base_rows],
            'original_near_duplicates_excluded': len(candidates) - len(base_rows),
            'validation_support': support,
            'variants': {},
        }
        for variant in VARIANTS:
            additional = []
            exclusions = Counter()
            seen = set(known)
            for row in extras.get(variant, []):
                normalized = normalize(row['text'])
                if 'source_id' in row and row['source_id'] not in used_ids:
                    exclusions['source_outside_train'] += 1
                elif reason := holdout.reason(normalized):
                    exclusions[f'validation_{reason}'] += 1
                elif normalized in seen:
                    exclusions['duplicate_in_train'] += 1
                else:
                    seen.add(normalized)
                    additional.append(row)
            training = base_rows + additional
            pipeline = model(seed)
            start = perf_counter()
            pipeline.fit([row['text'] for row in training], encoder.transform(labels_of(training)))
            elapsed = perf_counter() - start
            predicted = predict(pipeline, validation_texts)
            metrics = {
                'train': len(training),
                'additional': len(additional),
                'excluded': dict(exclusions),
                'macro_f1': f1_score(truth, predicted, average='macro', zero_division=0),
                'micro_f1': f1_score(truth, predicted, average='micro', zero_division=0),
                'subset_accuracy': accuracy_score(truth, predicted),
                'f1_by_label': dict(zip(encoder.classes_, f1_score(truth, predicted, average=None, zero_division=0).tolist())),
                'fit_seconds': round(elapsed, 2),
            }
            result['variants'][variant] = metrics
            if seed == seeds[0]:
                joblib.dump({'pipeline': pipeline, 'labels': list(encoder.classes_), 'seed': seed}, out / f'{variant}.joblib', compress=3)
            print(f'{seed} {variant}: n={len(training)} macro-F1={metrics["macro_f1"]:.4f} ({elapsed:.1f} s)', flush=True)
        runs.append(result)
    payload = {
        'sources_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (BASE, MANUAL, SYNTH)},
        'model': 'word and character TF-IDF + one-vs-rest balanced LinearSVC',
        'scikit_learn': sklearn.__version__,
        'split_policy': 'first StratifiedGroupKFold fold per seed; grouped by normalized text and filtered for validation near duplicates',
        'runs': runs,
    }
    (out / 'metrics.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return runs


def write_report(runs, path, out):
    def summary(values):
        return f'{mean(values):.4f} ± {stdev(values) if len(values) > 1 else 0:.4f}'

    lines = [
        '# Классификация эмоций при четырёх вариантах обучения', '',
        'Сравнили четыре варианта на многометочной классификации семи эмоций. '
        'Во всех вариантах использовали словный TF‑IDF (1–2 граммы), символьный TF‑IDF (3–5 грамм) '
        'и LinearSVC с балансировкой классов по схеме «один против остальных».', '',
        f'Для каждого из seed {", ".join(str(run["seed"]) for run in runs)} отложили примерно 20% исходного '
        '`train` CEDR-M7. В пределах одного seed все варианты проверяли на одних и тех же текстах. '
        'Совпадающие нормализованные тексты держали в одной группе. Близкие к валидации тексты исключили '
        'из обучения. Синтетические записи допускались только при наличии их исходника в обучающей части. '
        'Официальный `test` остаётся для итоговой оценки.', '',
        'Среднее ± стандартное отклонение по разбиениям.', '',
        '| Набор обучения | Macro-F1 | Micro-F1 | Точное совпадение всех меток | Δ Macro-F1 к базовому, п.п. |',
        '|---|---:|---:|---:|---:|',
    ]
    for variant, name in VARIANTS.items():
        items = [run['variants'][variant] for run in runs]
        delta = mean(item['macro_f1'] - run['variants']['base']['macro_f1'] for run, item in zip(runs, items))
        scores = [summary([item[key] for item in items]) for key in ('macro_f1', 'micro_f1', 'subset_accuracy')]
        lines.append(f'| {name} | ' + ' | '.join(scores) + f' | {100 * delta:+.2f} |')
    lines += ['', '## Сравнение с базовым вариантом', '']
    for variant, name in VARIANTS.items():
        if variant == 'base':
            continue
        deltas = [run['variants'][variant]['macro_f1'] - run['variants']['base']['macro_f1'] for run in runs]
        wins = sum(delta > 0 for delta in deltas)
        lines.append(f'- **{name}** дал изменение Macro-F1 на {100 * mean(deltas):+.2f} п.п. '
                     f'Результат выше базового в {wins} из {len(deltas)} разбиений.')
    lines += ['', '## Средний F1 по эмоциям', '', '| Эмоция | Исходный train | + Ручные | + Синтетика | + Оба набора |', '|---|---:|---:|---:|---:|']
    for label in sorted(LABELS):
        values = [mean(run['variants'][variant]['f1_by_label'][label] for run in runs) for variant in VARIANTS]
        lines.append(f'| {label} | ' + ' | '.join(f'{value:.4f}' for value in values) + ' |')
    lines += ['', '## Размеры выборок', '', '| Seed | Исходный train | Валидация | Добавлено вручную | Добавлено синтетики | Disgust в валидации |', '|---|---:|---:|---:|---:|---:|']
    for run in runs:
        variants = run['variants']
        lines.append(f'| {run["seed"]} | {variants["base"]["train"]} | {len(run["validation_ids"])} | {variants["manual"]["additional"]} | {variants["synthetic"]["additional"]} | {run["validation_support"]["disgust"]} |')
    lines += ['', 'Число добавленных ручных и синтетических строк различается, поэтому сравнение отражает '
              'эффект двух доступных наборов при их фактическом объёме. Для `disgust` контрольных примеров '
              'мало. Разбиения могут пересекаться, поэтому разброс метрик носит описательный характер.', '',
              f'Подробные метрики и списки ID сохранены в `{out.relative_to(ROOT)}/metrics.json`. '
              f'В этой же папке сохранены четыре модели для seed {runs[0]["seed"]}.', '',
              '## Повторный запуск', '', '```bash',
              'uv run --with scikit-learn==1.7.2 python scripts/train_text_experiment.py --seeds '
              + ' '.join(str(run['seed']) for run in runs), '```']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 137, 256])
    args = parser.parse_args()
    out = ROOT / 'data/experiments/text_comparison'
    runs = run(args.seeds, out)
    write_report(runs, ROOT / 'docs/text_experiment.md', out)


if __name__ == '__main__':
    main()
