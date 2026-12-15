"""Общий журнал для синтеза текстов и фото."""

import json
import random
import time
from collections import Counter

from common import SEED, save_json, write_rows


class Journal:
    """Считает попытки, принятые примеры и причины отказа."""

    def __init__(self, folder, filename, fields, quotas, settings):
        """Готовит новый журнал с заданным числом примеров каждого вида."""
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.table = folder / filename
        self.fields = fields
        self.quotas = quotas
        self.settings = settings
        self.rows = []
        self.accepted = Counter()
        self.attempts = Counter()
        self.generated = Counter()
        self.seconds = Counter()
        self.reasons = {name: Counter() for name in quotas}
        self.start = time.monotonic()
        if self.table.exists():
            raise FileExistsError(self.table)
        self.log = (folder / "attempts.jsonl").open("x", encoding="utf-8")

    def record(self, method, seed, source, generated, reason, row, seconds):
        """Записывает одну попытку вместе со временем и решением."""
        self.attempts[method] += 1
        self.generated[method] += int(generated)
        self.seconds[method] += seconds
        if reason:
            self.reasons[method][reason] += 1
        else:
            self.accepted[method] += 1
            self.rows.append(row)
        event = {
            "method": method,
            "seed": seed,
            "source": source,
            "generated": generated,
            "reason": reason,
            "row": row,
            "seconds": seconds,
        }
        self.log.write(json.dumps(event, ensure_ascii=False) + "\n")

    def summary(self, method):
        """Сводит все попытки одного способа в одну строку отчёта."""
        return {
            "attempted": self.attempts[method],
            "generated": self.generated[method],
            "accepted": self.accepted[method],
            "rejected": sum(self.reasons[method].values()),
            "reasons": dict(self.reasons[method]),
            "seconds": round(self.seconds[method], 2),
        }

    def save(self):
        """Сохраняет готовые данные и счётчики по каждому способу."""
        self.log.flush()
        write_rows(self.table, self.fields, self.rows)
        save_json(
            self.folder / "report.json",
            {
                "configuration": self.settings,
                "quotas": self.quotas,
                "methods": {method: self.summary(method) for method in self.quotas},
                "accepted_total": len(self.rows),
                "wall_seconds": round(time.monotonic() - self.start, 2),
                "complete": all(self.accepted[m] >= n for m, n in self.quotas.items()),
            },
        )

    def finish(self, originals=None):
        """Готовит случайные примеры для проверки человеком."""
        try:
            self.save()
        finally:
            self.log.close()
        sample = random.Random(SEED + 100).sample(self.rows, min(100, len(self.rows)))
        fields = self.fields.copy()
        if originals is not None:
            fields.append("original_text")
            sample = [
                dict(row, original_text=originals[row["source_id"]]) for row in sample
            ]
        fields.extend(["review_status", "reviewer", "notes"])
        write_rows(self.folder / "manual_review_100.csv", fields, sample)
