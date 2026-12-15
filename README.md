# Сравнительный анализ влияния ручного и искусственного обогащения данных на качество и устойчивость обучения моделей машинного обучения


## Результаты экспериментов

[Сравнение четырёх вариантов](docs/comparison.md) · [CSV](docs/comparison.csv) · [Эмоции](docs/text_experiment.md) · [Детекция ям](docs/image_experiment.md) · [Отчёт о синтезе](docs/synthesis_report.md)

Сравниваем исходную выборку, добавление ручных данных, синтетики и обоих наборов. Для текстов использовали TF-IDF и LinearSVC на трёх разбиениях, для фото — собственный CenterDetector с нуля на одном разбиении. Результаты относятся к валидации. Проверку примеров выполнил ИИ, независимая ручная проверка остаётся открытой.

Чтобы получить таблицу из сохранённых обезличенных метрик сразу после клонирования, выполните `python3 scripts/compare_enrichment.py`. При наличии локальных прогонов скрипт использует их результаты из `data/experiments/`.

## Как повторить обучение

Рабочая директория — корень репозитория. Подойдёт Python 3.12. Для обучения на готовой синтетике ключи и загрузка SDXL не требуются.

1. Установите зависимости командой `uv sync --locked --extra experiments` и активируйте окружение `source .venv/bin/activate`.
2. В [папке курсовой на Google Диске](https://drive.google.com/drive/folders/162Bk3giocD5z5uXAV0uh6mpHCjJ9jhkR?hl=ru) возьмите `coursework-synth-7528-3000.zip` и `yami_razmet.zip`. Первый архив распакуйте в корень проекта, второй — в `data/raw/google-drive/`. Должны появиться `data/synth/text/synth.csv`, `data/synth/images/manifest.csv` и `data/raw/google-drive/potholes_manual/images/`.
3. Для исходных данных используйте командный архив `coursework-datasets.zip`. Из него скопируйте только `data/raw/cedr-m7/train.csv` с сохранением пути. Для фото выполните `python scripts/import_potholes.py /путь/к/coursework-datasets.zip` один раз в чистом проекте. Скрипт извлечёт только train, создаст фолды и выберет 3 000 исходников. При наличии распакованного train см. [подготовку фолдов](docs/synthesis.md).
4. Выполните команды ниже. На Mac с Apple Silicon можно добавить `--device mps` к обоим вызовам `train_image_scratch.py`. По умолчанию используется CPU.

```bash
python -m unittest discover -s tests
python scripts/validate_synth.py text
python scripts/validate_synth.py images
python scripts/prepare_image_full.py --check-synthetic
python scripts/train_text_experiment.py
python scripts/train_image_scratch.py --full
python scripts/train_image_scratch.py --full --compare
python scripts/verify_image_full.py
python scripts/compare_enrichment.py
```

Контрольная сумма SHA-256 архива синтетики из 7 528 текстов и 3 000 фото — `7e3d7999ef221469ffc931b253d06fc71a1b92b496d62492c350809bc587bc68`. Для новой генерации используйте отдельную рабочую копию и [инструкции](docs/synthesis.md). Для SDXL дополнительно установите `uv sync --locked --extra experiments --extra inpainting`.

## Данные

- **CEDR-M7**: 9410 русских текстов, 7 эмоций, MIT. [Hugging Face](https://huggingface.co/datasets/Aniemore/cedr-m7)
- **Potholes Detection**: 13 767 фото дорог с рамками ям, формат YOLOv8, CC BY 4.0. [Roboflow](https://universe.roboflow.com/project-ssayl/potholes-detection-d4rma)

Исходные датасеты скачивают ноутбуки в `data/raw/`. В Git хранятся готовые материалы по разметке отзывов.

## Ручной сбор

- **Тексты.** 350 отзывов из App Store на приложения, игры и доставку, по 50 на каждый из семи классов. Два аннотатора разметили одни и те же отзывы независимо. Совпали 240 из 350 ответов (68,6%), κ Коэна — 0,633. [Краткие правила](annotation/codebook_text.md) · [Полный протокол](annotation/codebook_text_full.md).
- **Фото ям.** 100 снимков, 15 собственных и 85 из набора Mendeley (CC BY 4.0). Источники и рамки для фото хранятся локально в `data/manual/images/`. Два аннотатора размечали фото независимо. [Правила разметки](annotation/codebook_images.md) · [Набор Mendeley](https://doi.org/10.17632/tp95cdvgm8.1).

### Материалы по отзывам

| Файл | Содержимое |
| --- | --- |
| [`dataset.csv`](data/manual/text/dataset.csv) | Отзывы и итоговые метки в формате `text,label` |
| [`sources.csv`](data/manual/text/sources.csv) | Ссылки, идентификаторы и даты источников |
| [`dual_annotations.csv`](data/manual/text/dual_annotations.csv) | Ответы Андрея (`andrey_label`) и Влада (`vlad_label`), итоговая метка (`final_label`) |
| [`dual_annotation_summary.json`](data/manual/text/dual_annotation_summary.json) | Распределения классов и показатели согласия |
| [`annotator.html`](data/manual/text/annotator.html) | Интерфейс для просмотра и разметки отзывов |

Откройте `annotator.html` в браузере. Клавиши `1`–`7` выбирают класс и переходят к следующему отзыву, стрелки листают отзывы, `0` снимает метку. Для независимой разметки нажмите «Начать новую разметку». Кнопка «Открыть CSV» загружает другой набор, а «Скачать CSV» выгружает размеченные отзывы. Промежуточные изменения сохраняются в браузере.

## Ноутбуки EDA

Нужен [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
```

В `.env` впишите `ROBOFLOW_API_KEY`, он нужен только для ноутбука с ямами.
Откройте ноутбук из `notebooks/` с ядром из `.venv` и выполните ячейки по порядку. Результаты уже сохранены, смотреть можно без запуска. Параметры скрипта сбора отзывов доступны через `uv run python scripts/collect_reviews.py --help`.

## Структура

```
notebooks/         загрузка данных и EDA
annotation/        правила разметки текста и изображений
data/manual/text/  результаты разметки отзывов
docs/              отчёты, сводные метрики и журнал
scripts/           сбор данных, синтез, обучение и проверка
tests/             тесты сбора, отбора и синтеза
```
