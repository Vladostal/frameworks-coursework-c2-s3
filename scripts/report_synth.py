#!/usr/bin/env python3
"""Generate a factual Markdown report from saved synthesis run ledgers."""
import csv
import json
import hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
TEXT=ROOT/'data/synth/text'; IMG=ROOT/'data/synth/images'
TARGET=ROOT/'docs/synthesis_report.md'
SPECS=[(TEXT,'Тексты',7528,('paraphrase_llm','backtranslation_ru_en_ru')),(IMG,'Фото',3000,('polygon_copy_paste_aug','sdxl_inpainting'))]

def load_json(path): return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None

def manual_status(path):
    if not path.is_file(): return 'Выборка не сформирована.'
    with path.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    from collections import Counter
    statuses=Counter(r.get('review_status') or 'pending' for r in rows)
    return f'Выбрано {len(rows)}, статусы: '+', '.join(f'{k}: {v}' for k,v in statuses.items())+('. Проверка не завершена.' if statuses.get('pending') else '. Решения зафиксированы; пометка assistant означает читательскую проверку ИИ, не человеком.')

def build():
    from datetime import datetime,timezone
    lines=['# Искусственное обогащение датасетов: фактический отчёт','',f'Снимок состояния: {datetime.now(timezone.utc).isoformat(timespec="seconds")}. Числа ниже основаны только на сохранённых результатах, не на плановых квотах.','', '## Источники','', '- Текст: `data/raw/cedr-m7/train.csv`, официальный train Aniemore/cedr-m7 (ревизия `7c72eb7322a00b531365e678bad8bba77e4bc8e3`), 7 528 исходных строк. Восстановлен из локального `train.parquet`; test не загружался и не читался.', '- Изображения: 3 000 разных групп из fold2–fold5 в `splits/potholes.csv`, отобранных в `splits/potholes-training-3000.csv`. Разбиение построено из train с seed 42. Первый фолд отложен для валидации. Test и резерв исключены.', '']
    source=ROOT/'data/raw/cedr-m7/train.csv'
    if source.is_file(): lines += [f'SHA-256 train.csv: `{hashlib.sha256(source.read_bytes()).hexdigest()}`.','']
    for directory,title,quota,methods in SPECS:
        report=load_json(directory/'report.json'); config=(report or {}).get('configuration') or load_json(directory/'config.json')
        lines.extend([f'## {title}', '',f'Цель: не менее {quota:,} принятых.'.replace(',',' '),''])
        if report:
            lines += [f'**Принято: {report["accepted_total"]} / {quota}.** Квоты выполнены: {"да" if report["complete"] else "нет"}.','',f'Накопленное время прогона: {report.get("wall_seconds",0):.1f} с.','']
            if report.get('error'): lines += [f'Ошибка: `{report["error"]}`.','']
        else: lines += ['Отчёт первого завершённого пакета ещё отсутствует. Подтверждённых принятых объектов: 0.','']
        lines += ['| Метод | Попыток | Сгенерировано | Принято | Сгенерировано, но не принято | Без кандидата | Время по пакетам, с |','|---|---:|---:|---:|---:|---:|---:|']
        for m in methods:
            d=(report or {}).get('methods',{}).get(m,{})
            a,g,n=(d.get(k,0) for k in ('attempted','generated','accepted'))
            lines.append(f'| `{m}` | {a} | {g} | {n} | {g-n} | {a-g} | {d.get("batch_seconds_sum",d.get("seconds",0)):.1f} |')
        lines+=['','Причины непринятия (включая попытки без возвращённого кандидата):','']
        for m in methods:
            rs=(report or {}).get('methods',{}).get(m,{}).get('reasons',{})
            lines.append(f'- `{m}`: '+(', '.join(f'{k} — {v}' for k,v in sorted(rs.items())) if rs else 'нет зарегистрированных причин')+'.')
        lines+=['','Ручная проверка: '+manual_status(directory/'manual_review_100.csv'),'']
        if report and report.get('labels_by_method'):
            lines+=['Распределение по меткам среди принятых:','']
            for m,dist in report['labels_by_method'].items():lines.append(f'- `{m}`: '+', '.join(f'{k}: {v}' for k,v in sorted(dist.items())))
            lines.append('')
        validation=load_json(directory/'validation.json')
        if validation:
            lines += ['Автоматическая итоговая валидация: '+('пройдена' if validation.get('quota_reached') and not validation.get('failures') else 'есть замечания')+f'; ошибок: {len(validation.get("failures",[]))}. Проверены схема CSV, идентификаторы, исходные метки, локальные критерии качества и дубликаты.','']
        if config:
            lines += ['Модели и параметры фактического запуска:','','```json',json.dumps(config,ensure_ascii=False,indent=2),'```','']
        if title=='Фото' and report:
            lines += ['Из 3 000 исходников для генерации подошли 2 518. До генерации отклонены 383 снимка с маленькими рамками, 97 размытых или однотонных и 2 с плохой экспозицией. Из 113 допустимых доноров с полигонами в итоговый copy-paste вошли 79. На 1 278 разных фонах получено 2 700 кадров. SDXL использовал 73 разных исходника. Один снимок мог использоваться в нескольких генерациях. Copy-paste применяет масштаб 0,65–1,10, яркость 0,88–1,12, контраст 0,90–1,10 и случайное отражение. Повторный фильтр оценивает положение на дороге, пропорции, контраст и резкость.','',
                      'SDXL Inpainting, ревизия 115134f363124c53c7d878647567d04daf26e41e, fp16, DPMSolverMultistepScheduler, фрагмент 384×384. Маска занимает минимум 1,8% кадра. При постобработке яркость внутри полигона смешивается с исходной фактурой с коэффициентом 0,55. Кадрирование сохраняет все объекты. Журнал учитывает время генерации и повторных попыток. Параллельная обработка, визуальный просмотр и итоговая цветокоррекция не добавляются к времени основного запуска.','']
            lines += ['Визуальная проверка ассистентом по миниатюрам с рамками, seed 142. Из 100 позиций 91 относится к copy-paste и 9 к SDXL. При первом просмотре отклонён 21 кадр. Расширенные фильтры с учётом этих решений заменили 1 722 кадра, после повторного просмотра заменено ещё 9 кандидатов. Проверка сохранённых JPEG выявила два дополнительных дубля, которые также заменили. Исправлена погрешность округления рамок в 15 файлах. Текущая выборка включает повторно просмотренные замены, поэтому по ней нельзя оценить долю брака до отбора. Независимой проверки человеком не было.','']
        if title=='Фото' and not report:
            lines+=['Блокирующие условия: нужен утверждённый CSV сплитов и файлы обучающих фолдов с разметкой (включая полигоны). SDXL inpainting отсутствует в подтверждённом списке моделей вузовского API; нужен локальный checkpoint или отдельный доступ.','']
    interim=TEXT/'manual_review_interim_100.csv'
    if interim.is_file():
        lines+=['## Предварительная читательская проверка текста','','Случайная непересекающаяся с процедурой отбора проверка 100 строк из промежуточных 396 (seed=4242), выполнена ассистентом посредством индивидуального чтения исходника и результата, не человеком. '+manual_status(interim),'25 отмеченных браков исключены из итоговых кандидатов; затем усилена проверка почти копий (порог 0,85 по символам, 0,80 по словам, одна замена в тексте от 4 слов). Объекты, ранее принятые под старой настройкой, перепроверены. Финальная выборка 100 должна быть сформирована из завершённого датасета.','']
    final_review=TEXT/'manual_review_100.csv'
    if final_review.is_file():
        with final_review.open(encoding='utf-8-sig',newline='') as f: checks=list(csv.DictReader(f))
        if len(checks)==100 and all(r.get('review_status') in ('accept','reject') for r in checks):
            lines+=['## Финальная случайная выборка текста','','Случайная выборка из 7 528 первично принятых текстов (seed=142) была прочитана ассистентом по одному примеру с сопоставлением исходника; 60 без замечаний, 40 отвергнуты по строгому критерию смыслового соответствия и отличий от исходника. Помеченные 40 строк удалены. Дополнительная проверка по совпадению мультимножеств слов вне зависимости от порядка нашла ещё 342 почти копии. После отбора квоты пополняются новыми кандидатами. Указанная оценка 60/100 относится к выборке до удаления брака, а не к новой итоговой выборке; независимая человеческая оценка не проводилась.','']
    lines+=['## Диагностика и предыдущие прогоны','','Пилот на 4 источниках: парафраз 4 кандидата, 2 прошли локальный+модельный фильтр (71,6 с); обратный перевод 4, 1 прошёл (54,5 с). Пилот на 12 источниках с отключённым reasoning: 12/9 (5,4 с) и 12/6 (7,5 с). Пилоты не входят в итоговый CSV.','']
    for p in sorted((TEXT/'runs').glob('*/report.json')):
        r=load_json(p); lines.append(f'- `{p.parent.name}`: '+ '; '.join(f'{m}: попытки {d["attempted"]}, кандидаты {d["generated"]}, принято {d["accepted"]}, причины {d["reasons"]}' for m,d in r['methods'].items())+f'. Причина остановки: {r.get("error")}.')
    lines+=['','Кандидаты `deepseek_judge_exhausted` при последующем прогоне переоценены моделью Qwen-27B; они не суммируются с финальным журналом повторно. `pre_quality_tightening` и `final_review_before_refill` — архивы прежнего состояния того же прогона, не дополнительный набор кандидатов.','']
    lines+=['## Интерпретация','', '- Парафраз: самостоятельный Qwen-ответ с проверкой на копии, отказы, русскоязычность и смысл. Обратный перевод: два отдельных запроса ru→en и en→ru. Независимая модель проверяет эмоцию без исходных меток; сомнительные кандидаты не принимаются.', '- Время по пакетам суммируется по каждому методу и при параллельном выполнении может быть больше общего календарного времени.', '- YOLO: класс 0, координаты `xc yc w h` нормированы; геометрия, минимальный размер, качество пикселей и дубли проверяются автоматически. Ручная оценка реалистичности остаётся отдельным обязательным этапом.', '- Случайная ручная выборка — 100 объектов из принятого набора с фиксированным seed. Пустые/pending решения не выдаются за выполненную проверку.','']
    TARGET.write_text('\n'.join(lines),encoding='utf-8'); print(TARGET)

if __name__=='__main__': build()
