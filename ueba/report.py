import base64
import html
import io
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .collector import connect
from .model import Detector


# A window is stamped at its end, so one extra window covers a scenario that finished
# mid-window. Training exclusion (cli.py) uses the same tail - otherwise a window counts
# as "scenario" for the metrics and as "normal" for the model.
LABEL_TAIL_SECONDS = 60


def load_scores(db_path):
    db = connect(db_path)
    rows = db.execute("SELECT ts, score, is_anomaly, explanation FROM scores ORDER BY ts").fetchall()
    db.close()
    return [
        {
            "ts": ts,
            "score": score,
            "is_anomaly": bool(flag),
            "explanation": json.loads(exp) if exp else None,
        }
        for ts, score, flag, exp in rows
    ]


def load_labels(labels_path):
    if not os.path.exists(labels_path):
        return []
    with open(labels_path, encoding="utf-8") as fh:
        return json.load(fh)


def metrics(scores, labels):
    """Detection rate per labelled scenario plus false positive rate on unlabelled windows."""
    per_scenario = []
    for label in labels:
        window = [s for s in scores if label["t_start"] <= s["ts"] <= label["t_end"] + LABEL_TAIL_SECONDS]
        flagged = [s for s in window if s["is_anomaly"]]
        threats = sorted({s["explanation"]["threat"] for s in flagged if s["explanation"]})
        per_scenario.append(
            {
                "scenario": label["scenario"],
                "windows": len(window),
                "flagged": len(flagged),
                "detected": bool(flagged),
                "threats": threats,
            }
        )

    def labelled(ts):
        return any(l["t_start"] <= ts <= l["t_end"] + LABEL_TAIL_SECONDS for l in labels)

    clean = [s for s in scores if not labelled(s["ts"])]
    fp = sum(1 for s in clean if s["is_anomaly"])
    return {
        "per_scenario": per_scenario,
        "detected": sum(1 for s in per_scenario if s["detected"]),
        "total_scenarios": len(per_scenario),
        "clean_windows": len(clean),
        "false_positives": fp,
        "fp_rate": fp / len(clean) if clean else 0.0,
    }


def _plot(scores, threshold, labels):
    times = [time.strftime("%H:%M", time.localtime(s["ts"])) for s in scores]
    xs = list(range(len(scores)))
    ys = [s["score"] for s in scores]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(xs, ys, linewidth=1.0, color="#2b6cb0", label="Ошибка реконструкции")
    ax.axhline(threshold, color="#c53030", linestyle="--", linewidth=1.0, label="Порог аномальности")
    anomalies = [(x, y) for x, y, s in zip(xs, ys, scores) if s["is_anomaly"]]
    if anomalies:
        ax.scatter(*zip(*anomalies), color="#c53030", s=18, zorder=3, label="Аномалии")

    for label in labels:
        inside = [x for x, s in zip(xs, scores) if label["t_start"] <= s["ts"] <= label["t_end"] + LABEL_TAIL_SECONDS]
        if inside:
            ax.axvspan(min(inside), max(inside), color="#f6ad55", alpha=0.25)

    step = max(len(xs) // 12, 1)
    ax.set_xticks(xs[::step])
    ax.set_xticklabels(times[::step], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("score")
    ax.legend(fontsize=8)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def build_report(db_path, model_path, out_path, labels_path="reports/labels.json"):
    scores = load_scores(db_path)
    if not scores:
        raise SystemExit(f"no scores in {db_path} - run `ueba detect` first")
    detector = Detector.load(model_path)
    labels = load_labels(labels_path)
    stats = metrics(scores, labels)
    png = _plot(scores, detector.threshold, labels)

    anomalies = [s for s in scores if s["is_anomaly"]]
    rows = []
    for item in anomalies:
        exp = item["explanation"] or {}
        drivers = ", ".join(f"{d['name']} z={d['z']}" for d in exp.get("drivers", [])) or "-"
        feats = ", ".join(
            f"{f['name']} {f['direction']} (z={f['z']}, {f['share']:.0%})"
            for f in exp.get("top_features", [])
        )
        rows.append(
            "<tr>"
            f"<td>{time.strftime('%d.%m %H:%M:%S', time.localtime(item['ts']))}</td>"
            f"<td class='num'>{item['score']:.4f}</td>"
            f"<td>{html.escape(exp.get('threat', '-'))}</td>"
            f"<td>{exp.get('mitre') or '-'}</td>"
            f"<td>{html.escape(drivers)}</td>"
            f"<td>{html.escape(feats)}</td>"
            "</tr>"
        )

    scenario_rows = "".join(
        "<tr>"
        f"<td>{html.escape(s['scenario'])}</td>"
        f"<td class='num'>{s['flagged']}/{s['windows']}</td>"
        f"<td>{'обнаружен' if s['detected'] else 'ПРОПУЩЕН'}</td>"
        f"<td>{html.escape(', '.join(s['threats']) or '-')}</td>"
        "</tr>"
        for s in stats["per_scenario"]
    )

    trained = time.strftime("%d.%m.%Y %H:%M", time.localtime(detector.meta.get("trained_at", 0)))
    doc = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>UEBA - отчёт об аномалиях</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 32px; color: #1a202c; max-width: 1200px; }}
h1 {{ font-size: 22px; }} h2 {{ font-size: 17px; margin-top: 28px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 8px; }}
th, td {{ border: 1px solid #cbd5e0; padding: 6px 8px; text-align: left; vertical-align: top; }}
th {{ background: #edf2f7; }} td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.cards {{ display: flex; gap: 16px; flex-wrap: wrap; margin-top: 12px; }}
.card {{ border: 1px solid #cbd5e0; border-radius: 6px; padding: 12px 16px; min-width: 150px; }}
.card b {{ display: block; font-size: 22px; }}
.card span {{ color: #4a5568; font-size: 12px; }}
img {{ max-width: 100%; margin-top: 12px; }}
</style></head><body>
<h1>UEBA - отчёт об обнаруженных аномалиях</h1>
<p>Сформирован {time.strftime('%d.%m.%Y %H:%M')}. Модель обучена {trained}
на {detector.meta.get('n_train', '?')} окнах, порог
{detector.threshold:.5f} (перцентиль {detector.meta.get('percentile', '?')}).</p>

<div class="cards">
  <div class="card"><b>{len(scores)}</b><span>проанализировано окон</span></div>
  <div class="card"><b>{len(anomalies)}</b><span>аномалий найдено</span></div>
  <div class="card"><b>{stats['detected']}/{stats['total_scenarios']}</b><span>сценариев обнаружено</span></div>
  <div class="card"><b>{stats['fp_rate']:.2%}</b><span>ложных срабатываний</span></div>
</div>

<h2>Скор аномальности во времени</h2>
<img src="data:image/png;base64,{png}" alt="anomaly score">

<h2>Результаты по сценариям тестирования</h2>
<table><tr><th>Сценарий</th><th>Помечено окон</th><th>Итог</th><th>Классификация</th></tr>
{scenario_rows or '<tr><td colspan="4">нет размеченных сценариев</td></tr>'}</table>

<h2>Обнаруженные аномалии</h2>
<p>«Сработавшие признаки» - то, по чему выбрано правило (отклонение от нормы в сигмах).
«Вклад в ошибку» - что дало сам факт срабатывания порога. Это разные сигналы:
автоэнкодер способен точно восстановить признак с огромным отклонением, поэтому
классификация опирается на отклонение, а не на долю ошибки.</p>
<table><tr><th>Время</th><th>Score</th><th>Классификация</th><th>MITRE</th>
<th>Сработавшие признаки</th><th>Вклад в ошибку</th></tr>
{''.join(rows) or '<tr><td colspan="6">аномалий не обнаружено</td></tr>'}</table>
</body></html>"""

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    print(
        f"report -> {out_path} | {len(anomalies)} anomalies, "
        f"{stats['detected']}/{stats['total_scenarios']} scenarios detected, "
        f"FP rate {stats['fp_rate']:.2%}"
    )
    return stats
