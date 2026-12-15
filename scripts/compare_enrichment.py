"""Summarize four comparable local runs per task."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/experiments'
NAMES = {'base':'Исходные', 'manual':'+ ручные данные', 'synthetic':'+ синтетика', 'combined':'+ ручные данные и синтетика'}


def metrics(name):
    return json.loads((DATA / name / 'metrics.json').read_text())


def main():
    global DATA
    if not any((DATA / name / 'metrics.json').exists() for name in
               ('text_comparison', 'images_controls', 'images_full_scratch')):
        DATA = ROOT / 'docs/metrics'
    runs = metrics('text_comparison')['runs']
    controls = metrics('images_controls')
    synth = metrics('images_full_scratch')
    for key in ('seed','epochs','validation_images','validation_boxes','validation_fold','original_images',
                'train_split_sha256','fold_manifest_sha256','synthetic_manifest_sha256','input_size',
                'parameters','pretrained','device','torch'):
        assert controls[key] == synth[key], key
    photos = {**controls['variants'], 'synthetic': synth['variants']['full']}
    lines = ['# Как изменилось качество при добавлении данных', '',
             'Метрики приведены в процентах. Изменения в процентных пунктах рассчитаны до округления относительно исходной выборки.', '']
    table = []
    for title, keys, names in [('Фото',('ap50','ap50_95'),('AP50','AP50–95')),
                               ('Тексты',('macro_f1','micro_f1'),('Macro-F1','Micro-F1'))]:
        lines += ['## '+title, '', f'| Обучение | Размер | {names[0]}, % | Δ, п.п. | {names[1]}, % | Δ, п.п. |',
                  '|---|---:|---:|---:|---:|---:|']
        values = {}
        for variant in NAMES:
            group = [photos[variant]] if title=='Фото' else [run['variants'][variant] for run in runs]
            sizes = [item['train_images' if title=='Фото' else 'train'] for item in group]
            values[variant] = (min(sizes),max(sizes),*[100*mean(item[key] for item in group) for key in keys])
        for variant, name in NAMES.items():
            low,high,a,b = values[variant]
            size = str(low) if low==high else f'{low}–{high}'
            da,db = a-values['base'][2], b-values['base'][3]
            row=[name,size,f'{a:.2f}',f'{da:+.2f}',f'{b:.2f}',f'{db:+.2f}']
            table.append([title,name,low,high,names[0],round(a,4),round(da,4),names[1],round(b,4),round(db,4)])
            for j,k in ((2,2),(4,3)):
                if values[variant][k]==max(v[k] for v in values.values()):
                    row[j]='**'+row[j]+'**'
            lines.append('| '+' | '.join(row)+' |')
        if title=='Фото':
            lines += ['', 'CenterDetector обучался с нуля на Mac M4. Общая валидация на 2 214 снимках fold1 с 5 730 рамками. Все модели начинали с одинаковых весов, seed 42. Каждая прошла 18 эпох с размером пакета 8. При увеличении выборки возрастало и число шагов оптимизатора.', '',
                      'К 3 000 исходникам добавляли 99 фото с рамками Андрея и/или 3 000 синтетических кадров (2 700 copy-paste и 300 SDXL). Файл Андрея для own_027.jpg пуст, у Влада есть рамка. Спорный снимок исключён. Результат относится к одному разбиению. Разница в объёме добавок не позволяет сравнивать эффективность одного ручного и одного синтетического примера.', '']
        else:
            lines += ['', 'TF-IDF и LinearSVC. Средние значения по трём разбиениям, seed 42, 137 и 256. Внутри каждого разбиения валидация одинакова. Добавлено 350 ручных примеров и/или 5 994–6 046 синтетических после исключения источников из валидации и близких повторов. Для класса disgust в валидации слишком мало примеров для надёжной оценки.', '',
                      'Обе задачи оценены на валидации. Официальные тестовые выборки не использовались.', '',
                      '[Тексты](text_experiment.md) · [Фотографии](image_experiment.md) · [Синтез](synthesis_report.md)']
    (ROOT/'docs/comparison.md').write_text('\n'.join(lines)+'\n')
    with (ROOT/'docs/comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,delimiter=';',lineterminator='\n')
        writer.writerow(['Задача','Вариант','Минимум','Максимум','Метрика 1','Значение 1, %','Δ 1, п.п.','Метрика 2','Значение 2, %','Δ 2, п.п.'])
        for row in table:
            writer.writerow([str(v).replace('.',',') if isinstance(v,float) else v for v in row])


if __name__=='__main__':
    main()
