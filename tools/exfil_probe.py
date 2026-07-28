"""Check the exfiltration rule (T1041) without sending anything to the network.

Windows does not count loopback bytes in net_io_counters, so a local-only transfer cannot
move bytes_sent_rate at all. Rather than push a gigabyte to a third party, this feeds the
trained detector a synthetic window: a typical window with the outbound rate raised to a
level a live exfiltration would produce, and everything else left untouched.

The typical window is reconstructed from the model checkpoint, so this runs with nothing
but models/ae.pt - the telemetry database is not part of the delivered solution.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ueba.collector import FEATURES
from ueba.detect import explain
from ueba.model import LOG_IDX, Detector


def typical_window(detector):
    """Undo the log1p compression on the stored means to get a window in raw units."""
    window = np.array(detector.mean, dtype=np.float64)
    window[LOG_IDX] = np.expm1(window[LOG_IDX])
    return window


def observed_max(db_path):
    if not os.path.exists(db_path):
        return None
    from ueba.model import load_samples

    _, X = load_samples(db_path)
    if X.ndim != 2 or not len(X):
        return None
    return float(X[:, FEATURES.index("bytes_sent_rate")].max())


def main(model_path="models/ae.pt", db_path="data/ueba.db", sent_mb_per_s=12.0):
    detector = Detector.load(model_path)
    baseline = typical_window(detector)

    probe = baseline.copy()
    probe[FEATURES.index("bytes_sent_rate")] = sent_mb_per_s * (1 << 20)
    probe[FEATURES.index("packets_sent_rate")] = 9000.0

    base_score, _, _ = detector.score(baseline.astype(np.float32))
    score, per_feature, normalized = detector.score(probe.astype(np.float32))
    verdict = explain(detector, per_feature, normalized)

    print(f"порог модели:            {detector.threshold:.4f}")
    print(f"score обычного окна:     {base_score:.4f}  (норма)")
    print(f"score окна с выгрузкой:  {score:.4f}  "
          f"({'АНОМАЛИЯ' if score > detector.threshold else 'не аномалия'})")
    print(f"исходящий в пробе:       {sent_mb_per_s:.1f} МБ/с")
    peak = observed_max(db_path)
    if peak is not None:
        print(f"максимум за наблюдения:  {peak / (1 << 20):.2f} МБ/с")
    print(f"классификация:           {verdict['threat']} [{verdict['mitre']}]")
    print("вклад признаков:")
    for feature in verdict["top_features"]:
        print(f"   {feature['name']:22s} {feature['direction']}, z={feature['z']}, "
              f"доля {feature['share']:.0%}")
    return score > detector.threshold and verdict["mitre"] == "T1041"


if __name__ == "__main__":
    ok = main()
    print("\nИТОГ:", "правило T1041 подтверждено" if ok else "правило T1041 НЕ сработало")
    raise SystemExit(0 if ok else 1)
