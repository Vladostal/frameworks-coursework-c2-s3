# Искусственное обогащение датасетов: фактический отчёт

Снимок состояния: 2026-12-14T12:40:18+00:00. Числа ниже основаны только на сохранённых результатах, не на плановых квотах.

## Источники

- Текст: `data/raw/cedr-m7/train.csv`, официальный train Aniemore/cedr-m7 (ревизия `7c72eb7322a00b531365e678bad8bba77e4bc8e3`), 7 528 исходных строк. Восстановлен из локального `train.parquet`; test не загружался и не читался.
- Изображения: 3 000 разных групп из fold2–fold5 в `splits/potholes.csv`, отобранных в `splits/potholes-training-3000.csv`. Разбиение построено из train с seed 42. Первый фолд отложен для валидации. Test и резерв исключены.

SHA-256 train.csv: `b9a59baa493b6e302d4392707f51f61d8d2b93e8bc966ea5ed35dc6197293d6a`.

## Тексты

Цель: не менее 7 528 принятых.

**Принято: 7528 / 7528.** Квоты выполнены: да.

Накопленное время прогона: 4185.5 с.

| Метод | Попыток | Сгенерировано | Принято | Сгенерировано, но не принято | Без кандидата | Время по пакетам, с |
|---|---:|---:|---:|---:|---:|---:|
| `paraphrase_llm` | 8168 | 8124 | 3764 | 4360 | 44 | 7651.1 |
| `backtranslation_ru_en_ru` | 11168 | 11087 | 3764 | 7323 | 81 | 13629.0 |

Причины непринятия (включая попытки без возвращённого кандидата):

- `paraphrase_llm`: duplicate_exact — 41, duplicate_near — 94, emotion_changed_or_uncertain — 1532, invalid_judgment — 7, manual_rejected — 24, missing_candidate — 44, near_source — 2561, not_fluent — 8, not_russian — 6, quota_reached — 61, semantic_change_or_uncertain — 26.
- `backtranslation_ru_en_ru`: duplicate_exact — 280, duplicate_near — 483, emotion_changed_or_uncertain — 2047, invalid_judgment — 17, length_outlier — 1, manual_rejected — 41, missing_candidate — 81, near_source — 4202, not_fluent — 14, not_russian — 10, quota_reached — 98, semantic_change_or_uncertain — 130.

Ручная проверка: Выбрано 100, статусы: reject: 40, accept: 60. Решения зафиксированы; пометка assistant означает читательскую проверку ИИ, не человеком.

Распределение по меткам среди принятых:

- `paraphrase_llm`: anger: 161, enthusiasm: 178, fear: 291, fear;anger: 1, fear;happiness: 2, happiness: 559, happiness;enthusiasm: 5, happiness;fear: 1, happiness;sadness: 2, neutral: 2021, sadness: 539, sadness;fear: 2, sadness;happiness: 2
- `backtranslation_ru_en_ru`: anger: 207, anger;happiness: 1, enthusiasm: 161, enthusiasm;sadness: 1, fear: 306, fear;anger: 1, fear;happiness: 2, fear;sadness: 1, happiness: 673, happiness;anger: 1, happiness;enthusiasm: 3, happiness;sadness: 1, neutral: 1677, sadness: 716, sadness;fear: 6, sadness;happiness: 7

Автоматическая итоговая валидация: пройдена; ошибок: 0. Проверены схема CSV, идентификаторы, исходные метки, локальные критерии качества и дубликаты.

Модели и параметры фактического запуска:

```json
{
  "source": "data/raw/cedr-m7/train.csv",
  "source_sha256": "b9a59baa493b6e302d4392707f51f61d8d2b93e8bc966ea5ed35dc6197293d6a",
  "seed": 42,
  "model": "qwen3.8-flash-next",
  "translator": "qwen3.8-flash-next",
  "judge": "qwen3.8-27b",
  "api": "https://api-ai.mai.ru/v1",
  "parameters": {
    "paraphrase_temperature": 0.8,
    "translate_en_temperature": 0.2,
    "translate_ru_temperature": 0.4,
    "judge_temperature": 0.1,
    "max_tokens": 12000,
    "enable_thinking": false,
    "batch_size": 40,
    "workers": 6,
    "near_copy_ratio": 0.9,
    "source_near_char_ratio": 0.85,
    "source_near_token_ratio": 0.8,
    "source_single_token_edit": true,
    "source_bag_token_ratio": 0.85,
    "judge_output": "compact_numeric",
    "min_russian_letter_ratio": 0.55
  },
  "quotas": {
    "paraphrase_llm": 3764,
    "backtranslation_ru_en_ru": 3764
  },
  "recover_from": "data/synth/text/runs/deepseek_judge_exhausted/attempts.jsonl"
}
```

## Фото

Цель: не менее 3 000 принятых.

**Принято: 3000 / 3000.** Квоты выполнены: да.

Накопленное время прогона: 3948.6 с.

| Метод | Попыток | Сгенерировано | Принято | Сгенерировано, но не принято | Без кандидата | Время по пакетам, с |
|---|---:|---:|---:|---:|---:|---:|
| `polygon_copy_paste_aug` | 25968 | 7820 | 2700 | 5120 | 18148 | 360.6 |
| `sdxl_inpainting` | 466 | 300 | 300 | 0 | 166 | 3788.2 |

Причины непринятия (включая попытки без возвращённого кандидата):

- `polygon_copy_paste_aug`: blur_or_uniform_image — 4, box_too_small — 55, duplicate_perceptual — 130, exposure — 1, illumination_mismatch — 2680, inconsistent_texture — 740, local_contrast_or_exposure — 150, no_nonoverlapping_road_placement — 4422, outside_central_road — 11, paste_size — 9804, patch_proportions — 951, placement_near_road_edge — 3101, same_base_and_donor — 13, unsuitable_road_region — 1174, visual_blurred_background — 6, visual_car — 1, visual_curb — 2, visual_diffuse_patch — 3, visual_hood — 2, visual_illumination — 2, visual_illustration — 1, visual_jpeg_duplicate — 2, visual_off_road — 3, visual_overexposure — 2, visual_road_barrier — 1, visual_snow_bank — 1, visual_unrealistic_scale — 4, visual_vegetation — 1, visual_watermark_overlap — 1.
- `sdxl_inpainting`: small_inpainting_mask — 166.

Ручная проверка: Выбрано 100, статусы: accept: 100. Решения зафиксированы; пометка assistant означает читательскую проверку ИИ, не человеком.

Автоматическая итоговая валидация: пройдена; ошибок: 0. Проверены схема CSV, идентификаторы, исходные метки, локальные критерии качества и дубликаты.

Модели и параметры фактического запуска:

```json
{
  "splits": "splits/potholes-training-3000.csv",
  "splits_sha256": "b832ef0fb0f3a33107066004823310421db7fed6356842da647912a4c9319ca2",
  "folds": [
    "fold1",
    "fold2",
    "fold3",
    "fold4",
    "fold5"
  ],
  "seed": 42,
  "quotas": {
    "polygon_copy_paste_aug": 2700,
    "sdxl_inpainting": 300
  },
  "min_box_edge": 0.015,
  "min_box_area": 0.001,
  "image_root": "data/raw/potholes",
  "sdxl": {
    "model": "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    "device": "mps",
    "steps": 10,
    "guidance_scale": 5.0,
    "strength": 0.85,
    "prompt": "Photorealistic road surface, realistic asphalt pothole with visible broken irregular edges and recessed dark gravel interior, natural daylight, same perspective and surface as the surrounding road, no additional objects.",
    "negative_prompt": "drawing, render, cartoon, rectangle, pasted cutout, watermark, text, car, person, surreal, blurred edges, patch, manhole"
  },
  "duplicate_dhash_distance": 2,
  "actual_folds": [
    "fold2",
    "fold3",
    "fold4",
    "fold5"
  ]
}
```

Из 3 000 исходников для генерации подошли 2 518. До генерации отклонены 383 снимка с маленькими рамками, 97 размытых или однотонных и 2 с плохой экспозицией. Из 113 допустимых доноров с полигонами в итоговый copy-paste вошли 79. На 1 278 разных фонах получено 2 700 кадров. SDXL использовал 73 разных исходника. Один снимок мог использоваться в нескольких генерациях. Copy-paste применяет масштаб 0,65–1,10, яркость 0,88–1,12, контраст 0,90–1,10 и случайное отражение. Повторный фильтр оценивает положение на дороге, пропорции, контраст и резкость.

SDXL Inpainting, ревизия 115134f363124c53c7d878647567d04daf26e41e, fp16, DPMSolverMultistepScheduler, фрагмент 384×384. Маска занимает минимум 1,8% кадра. При постобработке яркость внутри полигона смешивается с исходной фактурой с коэффициентом 0,55. Кадрирование сохраняет все объекты. Журнал учитывает время генерации и повторных попыток. Параллельная обработка, визуальный просмотр и итоговая цветокоррекция не добавляются к времени основного запуска.

Визуальная проверка ассистентом по миниатюрам с рамками, seed 142. Из 100 позиций 91 относится к copy-paste и 9 к SDXL. При первом просмотре отклонён 21 кадр. Расширенные фильтры с учётом этих решений заменили 1 722 кадра, после повторного просмотра заменено ещё 9 кандидатов. Проверка сохранённых JPEG выявила два дополнительных дубля, которые также заменили. Исправлена погрешность округления рамок в 15 файлах. Текущая выборка включает повторно просмотренные замены, поэтому по ней нельзя оценить долю брака до отбора. Независимой проверки человеком не было.

## Предварительная читательская проверка текста

Случайная непересекающаяся с процедурой отбора проверка 100 строк из промежуточных 396 (seed=4242), выполнена ассистентом посредством индивидуального чтения исходника и результата, не человеком. Выбрано 100, статусы: reject: 25, accept: 75. Решения зафиксированы; пометка assistant означает читательскую проверку ИИ, не человеком.
25 отмеченных браков исключены из итоговых кандидатов; затем усилена проверка почти копий (порог 0,85 по символам, 0,80 по словам, одна замена в тексте от 4 слов). Объекты, ранее принятые под старой настройкой, перепроверены. Финальная выборка 100 должна быть сформирована из завершённого датасета.

## Финальная случайная выборка текста

Случайная выборка из 7 528 первично принятых текстов (seed=142) была прочитана ассистентом по одному примеру с сопоставлением исходника; 60 без замечаний, 40 отвергнуты по строгому критерию смыслового соответствия и отличий от исходника. Помеченные 40 строк удалены. Дополнительная проверка по совпадению мультимножеств слов вне зависимости от порядка нашла ещё 342 почти копии. После отбора квоты пополняются новыми кандидатами. Указанная оценка 60/100 относится к выборке до удаления брака, а не к новой итоговой выборке; независимая человеческая оценка не проводилась.

## Диагностика и предыдущие прогоны

Пилот на 4 источниках: парафраз 4 кандидата, 2 прошли локальный+модельный фильтр (71,6 с); обратный перевод 4, 1 прошёл (54,5 с). Пилот на 12 источниках с отключённым reasoning: 12/9 (5,4 с) и 12/6 (7,5 с). Пилоты не входят в итоговый CSV.

- `deepseek_judge_exhausted`: paraphrase_llm: попытки 120, кандидаты 120, принято 0, причины {'quality_check_error': 117, 'near_source': 3}; backtranslation_ru_en_ru: попытки 120, кандидаты 119, принято 0, причины {'quality_check_error': 94, 'near_source': 25, 'missing_candidate': 1}. Причина остановки: KeyboardInterrupt: .
- `final_review_before_refill`: paraphrase_llm: попытки 7648, кандидаты 7606, принято 3764, причины {'emotion_changed_or_uncertain': 1441, 'near_source': 2190, 'manual_rejected': 11, 'semantic_change_or_uncertain': 23, 'duplicate_near': 69, 'not_fluent': 6, 'missing_candidate': 42, 'invalid_judgment': 6, 'not_russian': 5, 'duplicate_exact': 32, 'quota_reached': 59}; backtranslation_ru_en_ru: попытки 10168, кандидаты 10092, принято 3764, причины {'emotion_changed_or_uncertain': 1874, 'semantic_change_or_uncertain': 115, 'near_source': 3649, 'missing_candidate': 76, 'manual_rejected': 14, 'not_russian': 9, 'invalid_judgment': 16, 'not_fluent': 10, 'duplicate_exact': 211, 'duplicate_near': 381, 'length_outlier': 1, 'quota_reached': 48}. Причина остановки: None.
- `initial_reasoning_failure`: paraphrase_llm: попытки 120, кандидаты 0, принято 0, причины {'api_or_response_error': 120}; backtranslation_ru_en_ru: попытки 120, кандидаты 0, принято 0, причины {'api_or_response_error': 120}. Причина остановки: RuntimeError: Repeated API failures.
- `pre_quality_tightening`: paraphrase_llm: попытки 360, кандидаты 360, принято 233, причины {'emotion_changed_or_uncertain': 83, 'near_source': 35, 'semantic_change_or_uncertain': 8, 'duplicate_near': 1}; backtranslation_ru_en_ru: попытки 360, кандидаты 358, принято 163, причины {'emotion_changed_or_uncertain': 77, 'semantic_change_or_uncertain': 36, 'near_source': 81, 'missing_candidate': 2, 'not_russian': 1}. Причина остановки: KeyboardInterrupt: .

Кандидаты `deepseek_judge_exhausted` при последующем прогоне переоценены моделью Qwen-27B; они не суммируются с финальным журналом повторно. `pre_quality_tightening` и `final_review_before_refill` — архивы прежнего состояния того же прогона, не дополнительный набор кандидатов.

## Интерпретация

- Парафраз: самостоятельный Qwen-ответ с проверкой на копии, отказы, русскоязычность и смысл. Обратный перевод: два отдельных запроса ru→en и en→ru. Независимая модель проверяет эмоцию без исходных меток; сомнительные кандидаты не принимаются.
- Время по пакетам суммируется по каждому методу и при параллельном выполнении может быть больше общего календарного времени.
- YOLO: класс 0, координаты `xc yc w h` нормированы; геометрия, минимальный размер, качество пикселей и дубли проверяются автоматически. Ручная оценка реалистичности остаётся отдельным обязательным этапом.
- Случайная ручная выборка — 100 объектов из принятого набора с фиксированным seed. Пустые/pending решения не выдаются за выполненную проверку.
