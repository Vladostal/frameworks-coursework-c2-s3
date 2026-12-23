"""Данные, проверка повторов и классификация эмоций."""

import difflib
import random
import re
import unicodedata
from collections import Counter, defaultdict
from time import perf_counter

import openpyxl
from common import (
    FOLDS,
    NOISE,
    REVIEWS,
    SEED,
    SYNTH_TEXT,
    TEXT_SPLIT,
    TEXTS,
    check_version,
    datasets,
    peak_memory,
    read_rows,
    write_rows,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC
from text_experiment import (
    class_scores,
    coverage,
    disgust_answers,
    quality,
    select_labels,
    training_sets,
)

SYNTH = SYNTH_TEXT / "synth.csv"
EMOTIONS = {
    "neutral": "Нейтральная",
    "happiness": "Радость",
    "sadness": "Печаль",
    "enthusiasm": "Удивление",
    "fear": "Страх",
    "anger": "Гнев",
    "disgust": "Отвращение",
}
LABELS = set(EMOTIONS)


def normalize(s):
    """Убирает различия в регистре, знаках и написании буквы ё."""
    return " ".join(
        re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold().replace("ё", "е"))
    )


def near(a, b):
    """Проверяет сходство строк по порядку символов."""
    if a == b:
        return True
    if not a or not b or min(len(a), len(b)) / max(len(a), len(b)) < 0.78:
        return False
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.90


class NearIndex:
    """Ищет похожие тексты по общим фрагментам."""

    def __init__(self):
        """Готовит хранилище для поиска похожих текстов."""
        self.exact = set()
        self.postings = defaultdict(set)

    @staticmethod
    def keys(s):
        """Делит строку на отрезки по пять символов."""
        return {s[i : i + 5] for i in range(max(1, len(s) - 4))}

    def add(self, s):
        """Запоминает текст и его части для поиска повторов."""
        if s in self.exact:
            return
        self.exact.add(s)
        for k in self.keys(s):
            self.postings[k].add(s)

    def reason(self, s):
        """Определяет точные и близкие повторы текста."""
        if s in self.exact:
            return "duplicate_exact"
        counts = Counter(v for k in self.keys(s) for v in self.postings.get(k, ()))
        for v, n in counts.items():
            if n >= max(1, min(len(s), len(v)) * 0.25) and near(s, v):
                return "duplicate_near"
        return None


def source_rows(path=TEXTS):
    """Проверяет исходные тексты и приводит номера к одному виду."""
    if path == TEXTS:
        check_version(
            TEXTS,
            "26f0b6561d9edcfa21f1dd83525b294decd467a9da1a061ee048174339c77c2d",
            "aebf01679a756c0848a4b7d3e6e983f09bf10691a6f4e1d96737e158f0c39b8f",
        )
    rows = read_rows(path)
    for row in rows:
        row["id"] = row["id"].removeprefix("cedr_train_")
        check_text(row)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Номера исходных текстов должны быть уникальными")
    return rows


def check_text(row):
    """Проверяет наличие текста и допустимые названия эмоций."""
    if not row["text"].strip() or not set(row["labels"].split(";")) <= LABELS:
        raise ValueError(f"Ошибка в тексте или метках строки {row.get('id')}")


def reviews():
    """Читает обе оценки из таблицы команды и выбирает итоговую метку."""
    check_version(
        REVIEWS, "a5cde0d9bc65ed039e1cfb1dcc4c413288d95b51f043b331de89acd4b8890fbb"
    )
    workbook = openpyxl.load_workbook(REVIEWS, read_only=True, data_only=True)
    records = []
    try:
        for text, first, second in workbook["data"].iter_rows(
            min_row=2, max_col=3, values_only=True
        ):
            if text is None:
                continue
            if first not in LABELS or second not in LABELS:
                raise ValueError("Проверьте ответы обоих участников")
            # Для всех 36 разногласий согласованная ранее метка совпадает с первой.
            records.append({"text": text, "labels": first, "andrey": first, "vlad": second})
    finally:
        workbook.close()
    if len(records) != 350 or len({r["text"] for r in records}) != 350:
        raise ValueError("В таблице должно быть 350 разных отзывов")
    return records


def synthetic_rows(source):
    """Сверяет метки каждого нового текста с метками его исходника."""
    parents = {r["id"]: r["labels"] for r in source}
    check_version(SYNTH, "c267553d9ca7b21731966107d38d1913ab310f7a71673186bf42414cf6ff7fe9")
    rows = read_rows(SYNTH)
    validate_synthetic(rows)
    for row in rows:
        check_text(row)
        labels = parents.get(row["source_id"], "")
        if set(labels.split(";")) != set(row["labels"].split(";")):
            raise ValueError(f"Проверьте исходник текста {row['id']}")
    return rows


def validate_synthetic(rows):
    """Проверяет число примеров, охват семи меток и повторы исходников."""
    counts = Counter(row["method"] for row in rows)
    if counts != {"paraphrase_llm": 3764, "backtranslation_ru_en_ru": 3764}:
        raise ValueError("Ожидалось по 3764 текста каждого вида")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Повторяется номер нового текста")
    if len({normalize(r["text"]) for r in rows}) != len(rows):
        raise ValueError("Повторяется текст")
    if len({(r["source_id"], r["method"]) for r in rows}) != len(rows):
        raise ValueError("Исходник использован повторно в одном способе")
    present = {label for group in labels_of(rows) for label in group}
    if present != LABELS:
        raise ValueError(f"Проверьте набор эмоций: {present ^ LABELS}")


def labels_of(rows):
    """Разделяет список эмоций каждого текста на метки."""
    return [row["labels"].split(";") for row in rows]


def model(seed):
    """Создаёт классификаторы на основе слов и частей слов."""
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            (
                "character",
                TfidfVectorizer(
                    analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True
                ),
            ),
        ]
    )
    classifier = OneVsRestClassifier(
        LinearSVC(C=1.0, loss="squared_hinge", class_weight="balanced", random_state=seed)
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def predict(pipeline, texts):
    """Выбирает эмоции с положительной оценкой или одну лучшую."""
    return select_labels(pipeline.decision_function(texts))


def with_typos(text, rng):
    """Иногда меняет местами две соседние буквы."""
    letters = list(text)
    for index in range(len(letters) - 1):
        left, right = letters[index : index + 2]
        if left.isalpha() and right.isalpha() and rng.random() < NOISE:
            letters[index : index + 2] = [right, left]
    return "".join(letters)


def text_folds(source):
    """Делит исходные тексты по общей таблице разбиений."""
    check_version(
        TEXT_SPLIT, "066564d3861465d4e83af23bc29f677badb9b63213a7cf68270c028617ed2da3"
    )
    split = {r["id"]: r for r in read_rows(TEXT_SPLIT)}
    if set(split) != {r["id"] for r in source}:
        raise ValueError("Номера текстов расходятся с разбиением")
    for fold in FOLDS:
        base, validation = [], []
        for row in source:
            entry = split[row["id"]]
            if str(fold) == entry["validation"]:
                validation.append(row)
            elif str(fold) not in entry["excluded"].split():
                base.append(row)
        yield fold, base, validation


def split_texts(source, manual, synthetic):
    """Отделяет проверочные тексты, их копии и пересказы."""
    for fold, base, validation in text_folds(source):
        holdout = NearIndex()
        for row in validation:
            holdout.add(normalize(row["text"]))
        allowed = {r["id"] for r in base}
        known = {normalize(r["text"]) for r in base}
        extras = [r for r in synthetic if r["source_id"] in allowed]
        variants = datasets([], manual, extras)
        for key, additions in variants.items():
            seen = set(known)
            training = base.copy()
            for row in additions:
                clean = normalize(row["text"])
                if clean not in seen and not holdout.reason(clean):
                    seen.add(clean)
                    training.append(row)
            variants[key] = training
        yield fold, variants, validation


def run_trial(key, training, base_size, encoder, texts, truth, typos):
    """Обучает модель и сравнивает её ответы на обучении и проверке."""
    examples = [row["text"] for row in training]
    target = encoder.transform(labels_of(training))
    pipeline = model(SEED)
    start = perf_counter()
    pipeline.fit(examples, target)
    seconds = perf_counter() - start

    _, train = quality(target, pipeline.decision_function(examples))
    scores = pipeline.decision_function(texts)
    clean, valid = quality(truth, scores)
    noisy = predict(pipeline, typos)
    words = pipeline["features"].named_transformers["word"]
    word_coverage, pair_coverage = coverage(words, texts)
    metrics = {
        **key,
        "train": len(training),
        "validation": len(texts),
        "seconds": seconds,
        "process_rss_bytes": peak_memory(),
        "features": pipeline["classifier"].n_features_in_,
        **{"train_" + name: value for name, value in train.items()},
        **valid,
        "gap": train["score"] - valid["score"],
        "secondary": f1_score(truth, clean, average="micro", zero_division=0),
        "noisy": f1_score(truth, noisy, average="macro", zero_division=0),
        "word_coverage": word_coverage,
        "pair_coverage": pair_coverage,
    }
    classes = class_scores(key, encoder.classes_, target, base_size, truth, clean)
    return pipeline, metrics, classes, scores


def train_texts(output, save_models=True):
    """Сравнивает полные наборы и равные добавки на пяти разбиениях."""
    import joblib

    output.mkdir(parents=True, exist_ok=True)
    source = source_rows()
    encoder = MultiLabelBinarizer(classes=sorted(LABELS)).fit([[]])
    results, diagnostics, classes, rare = [], [], [], []
    main_fields = (
        "fold",
        "variant",
        "train",
        "validation",
        "seconds",
        "process_rss_bytes",
        "score",
        "secondary",
        "noisy",
    )
    for fold, variants, validation in split_texts(
        source, reviews(), synthetic_rows(source)
    ):
        texts = [row["text"] for row in validation]
        truth = encoder.transform(labels_of(validation))
        rng = random.Random(SEED + fold)
        typos = [with_typos(text, rng) for text in texts]
        for name, seed, share, rows in training_sets(variants):
            key = {"fold": fold, "variant": name, "seed": seed, "share": share}
            pipeline, row, detail, scores = run_trial(
                key, rows, len(variants["base"]), encoder, texts, truth, typos
            )
            diagnostics.append(row)
            classes.extend(detail)
            if share == 1 and name in variants:
                results.append({"task": "text", **{k: row[k] for k in main_fields}})
                rare.extend(
                    disgust_answers(fold, name, validation, encoder.classes_, scores)
                )
                if save_models:
                    joblib.dump(
                        (pipeline, encoder.classes_),
                        output / f"{fold}_{name}.joblib",
                        compress=3,
                    )
        print(f"Готово разбиение {fold}")
    write_rows(output / "text_diagnostics.csv", list(diagnostics[0]), diagnostics)
    write_rows(output / "text_classes.csv", list(classes[0]), classes)
    write_rows(output / "disgust.csv", list(rare[0]), rare)
    return results
