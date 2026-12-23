"""Таблицы и графики для обеих задач."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import FOLDS, RESULTS, VARIANTS

COLORS = ["#37536b", "#af620e", "#067f73", "#a3355a"]


def saved_scores(task):
    """Выбирает все результаты одной задачи."""
    data = pd.read_csv(RESULTS / "results.csv")
    return data[data.task == task].copy()


def summarize(scores):
    """Считает среднее, разброс и падение качества при шуме."""
    expected = {(fold, name) for fold in FOLDS for name in VARIANTS}
    if set(zip(scores.fold, scores.variant)) != expected or len(scores) != len(expected):
        raise ValueError("Нужен один результат для каждого набора и разбиения")
    table = scores.groupby("variant").agg(
        mean=("score", "mean"),
        spread=("score", "std"),
        noise=("noisy", "mean"),
        extra=("secondary", "mean"),
        seconds=("seconds", "sum"),
        memory=("process_rss_bytes", "max"),
    )
    table = table.loc[list(VARIANTS)].rename(index=VARIANTS)
    table["drop"] = table["mean"] - table.noise
    table["half"] = 2.776 * table.spread / np.sqrt(len(FOLDS))
    table["memory"] /= 1024**2
    table[["mean", "spread", "noise", "extra", "drop", "half"]] *= 100
    secondary = "Micro-F1" if scores.task.iloc[0] == "text" else "AP50-95"
    table.columns = [
        "Среднее",
        "Разброс",
        "С шумом",
        secondary,
        "Секунды",
        "Память, МиБ",
        "Падение",
        "Половина интервала",
    ]
    table.index.name = "Данные"
    return table.round(2)


def compare(scores, reference, output):
    """Сверяет размеры выборок и метрики нового запуска с итоговой таблицей."""
    keys = ["fold", "variant"]
    current = scores.set_index(keys).sort_index()
    saved = reference.set_index(keys).sort_index()
    sizes = ["train", "validation"]
    pd.testing.assert_frame_equal(current[sizes], saved[sizes], check_dtype=False)
    metrics = ["score", "noisy", "secondary"]
    if "equal_steps" in current and current.equal_steps.notna().any():
        metrics.append("equal_steps")
    gap = (current[metrics] - saved[metrics]) * 100
    scores.to_csv(output / "results.csv", index=False)
    gap.to_csv(output / "difference.csv")
    return gap.abs().max()


def plot_scores(scores):
    """Показывает разброс по разбиениям и влияние шума."""
    metric = "Macro-F1" if scores.task.iloc[0] == "text" else "AP50"
    _, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for (name, label), color in zip(VARIANTS.items(), COLORS):
        data = scores[scores.variant == name].sort_values("fold")
        axes[0].plot(data.fold, data.score * 100, "o-", color=color, label=label)
        means = data[["score", "noisy"]].mean() * 100
        axes[1].plot([0, 1], means, "o-", color=color)
    axes[0].set(title="Качество по разбиениям", xticks=list(FOLDS), xlabel="Разбиение")
    axes[0].legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    axes[1].set_xticks([0, 1], ["Исходные данные", "С искажениями"])
    axes[1].set_title("Среднее по пяти разбиениям")
    for ax in axes:
        ax.set_ylabel(f"{metric}, %")
        ax.grid(alpha=0.18)
    plt.show()


def generation_counts(folder):
    """Сводит итоги отбора, время и самую частую причину отказа."""
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    labels = {
        "near_source": "Почти копия",
        "emotion_changed_or_uncertain": "Не совпала эмоция",
        "no_nonoverlapping_road_placement": "Нет места для ямы",
        "paste_size": "Размер вставки",
        "small_inpainting_mask": "Малая маска",
    }
    rows = {}
    for method, result in report["methods"].items():
        reasons = result["reasons"]
        common = max(reasons, key=reasons.get, default=None)
        cause = labels.get(common, common)
        rows[method] = {
            "Попытки": result["attempted"],
            "Создано": result["generated"],
            "Принято": result["accepted"],
            "Отклонено попыток": result["rejected"],
            "Время, с": result.get("batch_seconds_sum", result.get("seconds")),
            "Частая причина": f"{cause} ({reasons[common]})" if common else "Нет отказов",
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def plot_groups(task, points=None):
    """Показывает сходство примеров на плоскости по готовым координатам."""
    if points is None:
        points = np.loadtxt(RESULTS / f"{task}.csv", delimiter=",")
    labels = ["Исходные", "Ручные", "Синтетика"]
    _, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for group, label, color in zip(np.split(points, 3), labels, COLORS):
        ax.scatter(*group.T, s=17, c=color, alpha=0.72, label=label)
    ax.axis("off")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, frameon=False)
    plt.show()
