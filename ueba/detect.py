import json
import time

import numpy as np

from .collector import Sampler, connect, keep_awake, log_run, wait_window, write_sample
from .model import Detector

# Detection and attribution use different signals on purpose.
#
# Detection is the reconstruction error: it answers "is this window unusual at all".
# Attribution is the z-score: it answers "which feature went off, and by how much".
#
# They cannot be the same signal. An autoencoder reconstructs some features almost
# perfectly no matter how extreme they get - during the port-scan run n_unique_remote_ports
# reached z=56 while contributing 0.62% of the error, and n_procs_from_temp reached z=24
# at 1.95%. Ranking rules by error share would therefore miss the very signature that
# defines the attack. Rules match on z, and the winning rule is the one whose trigger
# deviates most - not the one that happens to sit earliest in the list.
SIGNIFICANT_Z = 2.0

# any: at least one of these must be elevated; all: every one of them must be;
# absent: none of these may be. Rule strength is the largest z among its triggers.
RULES = [
    {
        "any": ["n_unique_remote_ports"],
        "threat": "Сканирование портов",
        "mitre": "T1046",
        "comment": "Резкий рост числа уникальных удалённых портов - характерный признак "
        "перебора портов с хоста. Всплеск n_conns_established усиливает вывод.",
    },
    {
        "all": ["n_unique_remote_ips", "n_external_ips"],
        "threat": "Разведка сети / связь с множеством внешних узлов",
        "mitre": "T1046",
        "comment": "Хост обращается к нехарактерно большому числу внешних адресов: сетевая "
        "разведка либо обращение к инфраструктуре управления.",
    },
    {
        "any": ["bytes_sent_rate"],
        "absent": ["bytes_recv_rate"],
        "threat": "Возможная эксфильтрация данных",
        "mitre": "T1041",
        "comment": "Исходящий трафик резко превышает норму при обычном входящем - типичный "
        "профиль выгрузки данных наружу.",
    },
    {
        "any": ["n_procs_from_temp"],
        "threat": "Запуск исполняемых файлов из временных каталогов",
        "mitre": "T1204",
        "comment": "Процессы стартуют из %TEMP%, Downloads, AppData\\Roaming или ProgramData "
        "- типичное место распаковки загруженной полезной нагрузки.",
    },
    {
        "any": ["n_proc_created", "n_new_procs"],
        "threat": "Массовый запуск процессов, возможна активность ВПО",
        "mitre": "T1059",
        "comment": "Всплеск числа запусков за окно. Рост n_unique_images вместе с ним "
        "означает разные исполняемые файлы, без него - многократный запуск одного и того же.",
    },
    {
        "any": ["n_listen_ports"],
        "threat": "Открытие множества слушающих портов",
        "mitre": "T1571",
        "comment": "На хосте резко выросло число портов в состоянии LISTEN - так выглядит "
        "поднятие бэкдора или несанкционированной службы.",
    },
    {
        "all": ["disk_read_rate", "disk_write_rate"],
        "threat": "Массовая обработка файлов, возможен шифровальщик",
        "mitre": "T1486",
        "comment": "Одновременный всплеск чтения и записи на диск - профиль массового "
        "перебора и перезаписи файлов.",
    },
    {
        "any": ["disk_read_rate"],
        "absent": ["disk_write_rate"],
        "threat": "Массовое чтение файлов, возможен сбор данных",
        "mitre": "T1005",
        "comment": "Резкий рост чтения с диска без сопоставимой записи - профиль обхода "
        "файловой системы и сбора данных перед выгрузкой.",
    },
    {
        "any": ["hour_sin", "hour_cos"],
        "threat": "Активность в нехарактерное время",
        "mitre": "T1078",
        "comment": "Отклонение дало само время суток: активность не соответствует обычному "
        "распорядку работы за этим ПК.",
    },
]


def classify(z_by_name):
    """Pick the rule whose trigger deviates most, so ordering in RULES does not decide."""
    elevated = {name: z for name, z in z_by_name.items() if z > SIGNIFICANT_Z}
    best = None
    for rule in RULES:
        triggers = rule.get("any", []) + rule.get("all", [])
        if not all(name in elevated for name in rule.get("all", [])):
            continue
        if rule.get("any") and not any(name in elevated for name in rule["any"]):
            continue
        if any(name in elevated for name in rule.get("absent", [])):
            continue
        strength = max(elevated.get(name, 0.0) for name in triggers)
        if best is None or strength > best[0]:
            best = (strength, rule)
    return best


def explain(detector, per_feature_error, normalized, top_k=3):
    names = detector.feature_names
    shares = per_feature_error / max(per_feature_error.sum(), 1e-12)
    order = np.argsort(per_feature_error)[::-1][:top_k]

    top_features = [
        {
            "name": names[i],
            "share": round(float(shares[i]), 4),
            "direction": "выше нормы" if normalized[i] > 0 else "ниже нормы",
            "z": round(float(normalized[i]), 2),
        }
        for i in order
    ]
    z_by_name = {name: float(z) for name, z in zip(names, normalized)}
    match = classify(z_by_name)
    if match is None:
        return {
            "threat": "Аномалия без классификации",
            "mitre": None,
            "comment": "Поведение отклоняется от профиля, но не подходит ни под одно известное правило.",
            "top_features": top_features,
            "drivers": [],
        }

    strength, rule = match
    triggers = rule.get("any", []) + rule.get("all", [])
    drivers = sorted(
        (
            {"name": name, "z": round(z_by_name[name], 2)}
            for name in triggers
            if z_by_name[name] > SIGNIFICANT_Z
        ),
        key=lambda item: -item["z"],
    )
    return {
        "threat": rule["threat"],
        "mitre": rule["mitre"],
        "comment": rule["comment"],
        "strength": round(strength, 2),
        "drivers": drivers,
        "top_features": top_features,
    }


def write_score(db, ts, score, is_anomaly, explanation):
    db.execute(
        "INSERT OR REPLACE INTO scores (ts, score, is_anomaly, explanation) VALUES (?, ?, ?, ?)",
        (ts, score, int(is_anomaly), json.dumps(explanation, ensure_ascii=False) if explanation else None),
    )
    db.commit()


def detect(db_path, model_path, interval=60, tick=2.0, limit=None, verbose=True):
    db = connect(db_path)
    detector = Detector.load(model_path)
    keep_awake(True)
    log_run(db, "detect_start")
    if verbose:
        trained = time.strftime("%Y-%m-%d %H:%M", time.localtime(detector.meta.get("trained_at", 0)))
        print(
            f"loaded model from {model_path} (trained {trained} on "
            f"{detector.meta.get('n_train', '?')} samples), threshold={detector.threshold:.5f}",
            flush=True,
        )

    sampler = Sampler()
    checked = 0
    failures = 0
    try:
        while limit is None or checked < limit:
            wait_window(sampler, interval, tick)
            try:
                ts, row = sampler.sample()
            except Exception as exc:
                failures += 1
                print(f"[{time.strftime('%H:%M:%S')}] окно пропущено ({exc}); всего пропусков: {failures}",
                      flush=True)
                continue
            write_sample(db, ts, row)
            score, per_feature, normalized = detector.score(row)
            is_anomaly = score > detector.threshold
            explanation = explain(detector, per_feature, normalized) if is_anomaly else None
            write_score(db, ts, score, is_anomaly, explanation)
            checked += 1
            if verbose:
                stamp = time.strftime("%H:%M:%S", time.localtime(ts))
                if is_anomaly:
                    feats = ", ".join(
                        f"{f['name']} {f['direction']} (z={f['z']})" for f in explanation["top_features"]
                    )
                    print(
                        f"[{stamp}] ANOMALY score={score:.4f} > {detector.threshold:.4f} | "
                        f"{explanation['threat']} [{explanation['mitre'] or '-'}] | {feats}",
                        flush=True,
                    )
                else:
                    print(f"[{stamp}] ok score={score:.4f}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        log_run(db, "detect_stop")
        keep_awake(False)
        db.close()
    return checked
