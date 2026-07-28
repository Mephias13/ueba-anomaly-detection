import json
import os
import time

import altair as alt
import pandas as pd
import streamlit as st

from ueba.collector import connect
from ueba.detect import SIGNIFICANT_Z
from ueba.model import Detector

DB_PATH = os.environ.get("UEBA_DB", "data/ueba.db")
MODEL_PATH = os.environ.get("UEBA_MODEL", "models/ae.pt")

SURFACE = "#171326"
PLANE = "#12101f"
INK = "#efeef5"
INK_MUTED = "#9d99b5"
GRID = "#241f3a"
SERIES = "#3987e5"
UNCLASSIFIED = "Аномалия без классификации"

# Status palette - fixed, never themed. Every band also carries a text label, so the
# colour is never the only channel. Validated for >= 3:1 against the surface above.
# Boundaries in multiples of the threshold. Spread over round decades so the bands stay
# legible on a log axis - at 1/2/5 the two middle bands collapsed to 6px apart.
BANDS = [
    (0.0, 1.0, "#0ca30c", "В пределах профиля"),
    (1.0, 3.0, "#fab219", "Умеренное отклонение"),
    (3.0, 10.0, "#ec835a", "Явная аномалия"),
    (10.0, 1e6, "#d03b3b", "Критическое отклонение"),
]

st.set_page_config(page_title="UEBA - мониторинг аномалий", layout="wide")

st.markdown(
    f"""
    <style>
    .stApp {{ background: {PLANE}; }}
    div[data-testid="stMetric"] {{
        background: {SURFACE};
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 16px 18px;
    }}
    div[data-testid="stMetricValue"] {{ font-size: 30px; }}
    div[data-testid="stMetricLabel"] {{ color: {INK_MUTED}; }}
    .verdict {{
        background: {SURFACE};
        border: 1px solid rgba(255,255,255,0.08);
        border-left: 3px solid {SERIES};
        border-radius: 14px;
        padding: 18px 22px;
        margin: 8px 0 4px 0;
        line-height: 1.65;
    }}
    .verdict b {{ color: {INK}; }}
    h1, h2, h3 {{ letter-spacing: -0.01em; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=30)
def load(db_path):
    db = connect(db_path)
    scores = pd.read_sql_query("SELECT ts, score, is_anomaly, explanation FROM scores ORDER BY ts", db)
    samples = pd.read_sql_query("SELECT COUNT(*) AS n, MIN(ts) AS first, MAX(ts) AS last FROM samples", db)
    db.close()
    if not scores.empty:
        scores["time"] = pd.to_datetime(scores["ts"], unit="s")
    return scores, samples.iloc[0]


def unpack(scores):
    """Flatten the stored explanations into columns for charting."""
    threats, mitres, drivers = [], [], []
    for raw in scores["explanation"]:
        # pandas turns SQL NULL into NaN, which is truthy - test the type, not the value
        item = json.loads(raw) if isinstance(raw, str) else {}
        threats.append(item.get("threat"))
        mitres.append(item.get("mitre"))
        drivers.append(item.get("drivers") or [])
    out = scores.copy()
    out["threat"] = threats
    out["mitre"] = mitres
    out["drivers"] = drivers
    return out


def band_of(ratio):
    for low, high, _, label in BANDS:
        if low <= ratio < high:
            return label
    return BANDS[-1][3]


def verdict(window, threshold, hours_label):
    """The written read-out: what the numbers mean, not just what they are."""
    total = len(window)
    anomalies = window[window["is_anomaly"] == 1]
    share = len(anomalies) / total if total else 0.0
    lines = []

    if total == 0:
        return "<div class='verdict'>За выбранный период данных нет.</div>"

    calm = "профиль стабилен" if share < 0.02 else (
        "профиль заметно шумит" if share < 0.15 else "профиль сильно отклоняется от обученного"
    )
    lines.append(
        f"За {hours_label} проанализировано <b>{total}</b> окон, отклонений выше порога - "
        f"<b>{len(anomalies)}</b> ({share:.1%}). Медиана скора <b>{window['score'].median():.3f}</b> "
        f"при пороге <b>{threshold:.3f}</b>, то есть {calm}."
    )

    if not anomalies.empty:
        counts = anomalies["threat"].value_counts()
        named = counts[counts.index.notna() & (counts.index != UNCLASSIFIED)]
        if not named.empty:
            listing = "; ".join(
                f"<b>{threat}</b>"
                + (lambda m: f" ({m.iloc[0]})" if len(m) else "")(
                    anomalies[anomalies["threat"] == threat]["mitre"].dropna()
                )
                + f" - {count}"
                for threat, count in named.items()
            )
            lines.append(f"Классифицировано: {listing}.")
        unclassified = int(anomalies["threat"].isna().sum() + (anomalies["threat"] == UNCLASSIFIED).sum())
        if unclassified:
            lines.append(
                f"Без классификации - <b>{unclassified}</b> из {len(anomalies)}: отклонение есть, "
                f"но ни одно правило не подошло, такие окна разбирает аналитик."
            )

        counter = {}
        for items in anomalies["drivers"]:
            for driver in items:
                counter[driver["name"]] = max(counter.get(driver["name"], 0), driver["z"])
        if counter:
            top = sorted(counter.items(), key=lambda kv: -kv[1])[:3]
            listing = ", ".join(f"<b>{name}</b> (до {z:.1f}σ)" for name, z in top)
            lines.append(f"Чаще всего срабатывание вызывали: {listing}.")

        peak = anomalies.loc[anomalies["score"].idxmax()]
        lines.append(
            f"Пик - <b>{peak['score']:.2f}</b> "
            f"({peak['score'] / threshold:.1f}× порога) в "
            f"{time.strftime('%d.%m %H:%M', time.localtime(peak['ts']))}, "
            f"зона «{band_of(peak['score'] / threshold)}»."
        )
    else:
        lines.append("Ни одно окно не превысило порог - поведение хоста укладывается в обученный профиль.")

    return "<div class='verdict'>" + "<br>".join(lines) + "</div>"


def score_chart(window, threshold):
    top = max(window["score"].max() * 1.6, threshold * 8)
    bottom = max(window["score"].min() * 0.6, 1e-3)

    bands = pd.DataFrame(
        [
            {
                "y0": max(low * threshold, bottom),
                "y1": min(high * threshold, top),
                "color": color,
                "label": label,
            }
            for low, high, color, label in BANDS
            if low * threshold < top and min(high * threshold, top) > bottom
        ]
    )
    x_end = window["time"].max()

    zones = (
        alt.Chart(bands)
        .mark_rect(opacity=0.13)
        .encode(
            y=alt.Y("y0:Q", scale=alt.Scale(type="log", domain=[bottom, top])),
            y2="y1:Q",
            color=alt.Color("color:N", scale=None, legend=None),
        )
    )
    # Centre each label in its band: on a log scale the middle is the geometric mean.
    # Anchoring to the band top crowded the two narrow bands into 3px of each other.
    centred = bands.assign(x=x_end, mid=(bands["y0"] * bands["y1"]) ** 0.5)
    zone_labels = (
        alt.Chart(centred)
        .mark_text(align="right", baseline="middle", dx=-10, fontSize=11, fontWeight=600)
        .encode(
            x=alt.X("x:T"),
            y=alt.Y("mid:Q"),
            text="label:N",
            color=alt.Color("color:N", scale=None, legend=None),
        )
    )
    line = (
        alt.Chart(window)
        .mark_line(color=SERIES, strokeWidth=2, clip=True)
        .encode(
            x=alt.X("time:T", axis=alt.Axis(title=None, format="%d.%m %H:%M", labelColor=INK_MUTED,
                                            gridColor=GRID, domainColor=GRID, tickColor=GRID)),
            y=alt.Y("score:Q", scale=alt.Scale(type="log", domain=[bottom, top]),
                    axis=alt.Axis(title="ошибка реконструкции", labelColor=INK_MUTED, titleColor=INK_MUTED,
                                  gridColor=GRID, domainColor=GRID, tickColor=GRID)),
            tooltip=[
                alt.Tooltip("time:T", title="время", format="%d.%m %H:%M:%S"),
                alt.Tooltip("score:Q", title="score", format=".4f"),
                alt.Tooltip("threat:N", title="классификация"),
                alt.Tooltip("mitre:N", title="MITRE"),
            ],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"y": [threshold]}))
        .mark_rule(color=INK_MUTED, strokeWidth=1, strokeDash=[4, 4])
        .encode(y="y:Q")
    )
    hits = window[window["is_anomaly"] == 1]
    points = (
        alt.Chart(hits)
        .mark_point(color="#d03b3b", size=90, filled=True, opacity=0.95,
                    stroke=SURFACE, strokeWidth=2, clip=True)
        .encode(
            x="time:T",
            y="score:Q",
            tooltip=[
                alt.Tooltip("time:T", title="время", format="%d.%m %H:%M:%S"),
                alt.Tooltip("score:Q", title="score", format=".4f"),
                alt.Tooltip("threat:N", title="классификация"),
                alt.Tooltip("mitre:N", title="MITRE"),
            ],
        )
    )
    layers = [zones, zone_labels, rule, line] + ([points] if not hits.empty else [])
    return (
        alt.layer(*layers)
        .properties(height=340)
        .configure_view(fill=SURFACE, stroke=None)
        .configure(background=SURFACE, padding={"left": 12, "right": 12, "top": 16, "bottom": 8})
    )


def bar_chart(frame, field, title, fmt_title):
    return (
        alt.Chart(frame)
        .mark_bar(color=SERIES, cornerRadiusEnd=4, size=18)
        .encode(
            x=alt.X("count:Q", axis=alt.Axis(title=title, labelColor=INK_MUTED, titleColor=INK_MUTED,
                                             gridColor=GRID, domainColor=GRID, tickColor=GRID)),
            y=alt.Y(f"{field}:N", sort="-x",
                    axis=alt.Axis(title=None, labelColor=INK, labelLimit=320, domainColor=GRID, tickColor=GRID)),
            tooltip=[alt.Tooltip(f"{field}:N", title=fmt_title), alt.Tooltip("count:Q", title="окон")],
        )
        .properties(height=max(120, 34 * len(frame)))
        .configure_view(fill=SURFACE, stroke=None)
        .configure(background=SURFACE, padding={"left": 12, "right": 16, "top": 12, "bottom": 8})
    )


if not os.path.exists(DB_PATH):
    st.title("UEBA - мониторинг аномальной активности")
    st.warning(f"База {DB_PATH} не найдена. Запустите `python -m ueba collect`.")
    st.stop()

scores, sample_stats = load(DB_PATH)
detector = Detector.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

st.title("UEBA - мониторинг аномальной активности")
if detector:
    trained = time.strftime("%d.%m.%Y %H:%M", time.localtime(detector.meta.get("trained_at", 0)))
    st.caption(
        f"Модель обучена {trained} на {detector.meta.get('n_train', '?')} окнах · "
        f"порог {detector.threshold:.4f} (перцентиль {detector.meta.get('percentile', '?')}) · "
        f"признаков {len(detector.feature_names)} · срабатывание правила от {SIGNIFICANT_Z}σ"
    )
else:
    st.warning("Модель не обучена: `python -m ueba train`")
    st.stop()

if scores.empty:
    st.info("Нет результатов анализа. Запустите `python -m ueba detect --model models/ae.pt`.")
    st.stop()

scores = unpack(scores)

# One filter row above everything it scopes - never inside a chart card.
periods = {"1 час": 1, "6 часов": 6, "24 часа": 24, "Всё время": None}
choice = st.radio("Период", list(periods), index=3, horizontal=True, label_visibility="collapsed")
hours = periods[choice]
window = scores if hours is None else scores[scores["ts"] >= scores["ts"].max() - hours * 3600]

anomalies = window[window["is_anomaly"] == 1]
col1, col2, col3, col4 = st.columns(4)
col1.metric("Проанализировано окон", f"{len(window)}")
col2.metric("Отклонений выше порога", f"{len(anomalies)}")
col3.metric("Доля аномальных окон", f"{len(anomalies) / len(window):.2%}" if len(window) else "-")
col4.metric("Собрано окон всего", f"{int(sample_stats['n'] or 0)}")

st.markdown(verdict(window, detector.threshold, choice.lower()), unsafe_allow_html=True)

st.subheader("Скор аномальности во времени")
st.caption(
    "Логарифмическая шкала: значения различаются на три порядка. Полосы - во сколько раз "
    "окно превышает порог, пунктир - сам порог, точки - сработавшие окна."
)
st.altair_chart(score_chart(window, detector.threshold), use_container_width=True)

# Full width, not side by side: threat names run to 48 characters and in a half-width
# column the labels took 294px of 326px, leaving 30px for the bars themselves.
st.subheader("Что обнаружено")
if anomalies.empty:
    st.caption("За период срабатываний нет.")
else:
    by_threat = (
        anomalies["threat"].fillna(UNCLASSIFIED)
        .value_counts().rename_axis("threat").reset_index(name="count")
    )
    st.altair_chart(bar_chart(by_threat, "threat", "окон", "классификация"), use_container_width=True)

st.subheader("Какие признаки вызывали срабатывание")
st.caption("Признак попадает сюда, когда его отклонение превысило порог значимости и по нему выбрано правило.")
rows = {}
for items in anomalies["drivers"]:
    for driver in items:
        rows[driver["name"]] = rows.get(driver["name"], 0) + 1
if not rows:
    st.caption("Ни одно правило не сработало по значимым признакам.")
else:
    frame = pd.DataFrame(sorted(rows.items(), key=lambda kv: -kv[1]), columns=["feature", "count"])
    st.altair_chart(bar_chart(frame, "feature", "срабатываний", "признак"), use_container_width=True)

st.subheader("Разбор срабатываний")
st.caption("Табличное представление тех же данных - значения читаются без опоры на цвет.")
if anomalies.empty:
    st.caption("Срабатываний за период нет.")
else:
    table = pd.DataFrame(
        {
            "Время": [time.strftime("%d.%m %H:%M:%S", time.localtime(t)) for t in anomalies["ts"]],
            "Score": anomalies["score"].round(4).values,
            "× порога": (anomalies["score"] / detector.threshold).round(1).values,
            "Зона": [band_of(s / detector.threshold) for s in anomalies["score"]],
            "Классификация": anomalies["threat"].fillna("-").values,
            "MITRE": anomalies["mitre"].fillna("-").values,
            "Сработавшие признаки": [
                ", ".join(f"{d['name']} {d['z']}σ" for d in items) or "-" for items in anomalies["drivers"]
            ],
        }
    ).iloc[::-1]
    st.dataframe(table, use_container_width=True, hide_index=True, height=min(420, 42 + 35 * len(table)))

st.caption("Данные кэшируются на 30 секунд. Обновите страницу, чтобы подтянуть свежие окна.")
