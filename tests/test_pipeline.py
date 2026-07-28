import json
import time

import numpy as np
import pytest

from ueba.collector import FEATURES, connect
from ueba.detect import explain
from ueba.model import Detector, train


def _synthetic_row(rng, anomalous=False):
    hour = rng.uniform(0, 24)
    row = {
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "is_weekend": float(rng.random() < 0.28),
        "n_procs": rng.normal(340, 8),
        "n_new_procs": rng.poisson(1.5),
        "n_unique_names": rng.normal(110, 4),
        "n_proc_created": rng.poisson(4),
        "n_unique_images": rng.poisson(3),
        "n_procs_from_temp": float(rng.random() < 0.05),
        "n_conns_established": rng.normal(110, 12),
        "n_unique_remote_ips": rng.normal(45, 6),
        "n_unique_remote_ports": rng.normal(22, 4),
        "n_listen_ports": rng.normal(37, 2),
        "n_external_ips": rng.normal(44, 6),
        "bytes_sent_rate": rng.lognormal(11, 0.6),
        "bytes_recv_rate": rng.lognormal(12, 0.6),
        "packets_sent_rate": rng.lognormal(8, 0.5),
        "packets_recv_rate": rng.lognormal(8.5, 0.5),
        "cpu_percent": abs(rng.normal(20, 8)),
        "mem_percent": rng.normal(78, 4),
        "disk_read_rate": rng.lognormal(11, 0.8),
        "disk_write_rate": rng.lognormal(12, 0.8),
    }
    if anomalous:
        row["n_unique_remote_ports"] = rng.normal(600, 40)
        row["n_conns_established"] = rng.normal(700, 50)
        row["n_unique_remote_ips"] = rng.normal(300, 20)
    return {k: float(max(v, 0.0)) for k, v in row.items()}


def _seed_db(path, n_normal=2000, seed=1):
    rng = np.random.default_rng(seed)
    db = connect(path)
    base = int(time.time()) - n_normal * 60
    for i in range(n_normal):
        db.execute(
            "INSERT OR REPLACE INTO samples (ts, data) VALUES (?, ?)",
            (base + i * 60, json.dumps(_synthetic_row(rng))),
        )
    db.commit()
    db.close()
    return rng


def test_detector_flags_anomalies_and_keeps_false_positives_low(tmp_path):
    db_path = str(tmp_path / "ueba.db")
    model_path = str(tmp_path / "ae.pt")
    rng = _seed_db(db_path)

    train(db_path, model_path, percentile=99.5, epochs=200, verbose=False)
    detector = Detector.load(model_path)

    anomalies = [detector.score(_synthetic_row(rng, anomalous=True))[0] for _ in range(20)]
    normals = [detector.score(_synthetic_row(rng))[0] for _ in range(500)]

    assert all(score > detector.threshold for score in anomalies), (
        f"missed anomalies: {sum(s <= detector.threshold for s in anomalies)}/20, "
        f"threshold={detector.threshold:.4f}, scores={sorted(anomalies)[:3]}"
    )
    fp_rate = np.mean([score > detector.threshold for score in normals])
    assert fp_rate < 0.02, f"false positive rate too high: {fp_rate:.2%}"


def test_saved_model_reloads_with_same_scores(tmp_path):
    db_path = str(tmp_path / "ueba.db")
    model_path = str(tmp_path / "ae.pt")
    rng = _seed_db(db_path, n_normal=500, seed=2)
    train(db_path, model_path, epochs=50, verbose=False)

    row = _synthetic_row(rng)
    first = Detector.load(model_path)
    second = Detector.load(model_path)
    assert first.threshold == second.threshold
    assert abs(first.score(row)[0] - second.score(row)[0]) < 1e-9


def test_feature_schema_matches_collector():
    assert len(FEATURES) == len(set(FEATURES))
    rng = np.random.default_rng(0)
    assert set(_synthetic_row(rng)) == set(FEATURES)


class _FakeDetector:
    feature_names = FEATURES


def _explain_with(elevated):
    """Error share follows z magnitude, the way a real reconstruction error would."""
    error = np.full(len(FEATURES), 0.001)
    normalized = np.zeros(len(FEATURES))
    for name, z in elevated.items():
        i = FEATURES.index(name)
        error[i] = z**2
        normalized[i] = z
    return explain(_FakeDetector(), error, normalized)


@pytest.mark.parametrize(
    "elevated,mitre",
    [
        ({"n_unique_remote_ports": 6, "n_conns_established": 5, "n_external_ips": 4}, "T1046"),
        ({"n_unique_remote_ports": 42, "disk_write_rate": 1.0, "hour_cos": 0.4}, "T1046"),
        ({"n_unique_remote_ips": 6, "n_external_ips": 5, "n_conns_established": 4}, "T1046"),
        ({"bytes_sent_rate": 7, "packets_sent_rate": 4, "cpu_percent": 3}, "T1041"),
        ({"n_new_procs": 6, "n_unique_names": 5, "cpu_percent": 4}, "T1059"),
        ({"n_proc_created": 6, "n_unique_images": 5, "cpu_percent": 4}, "T1059"),
        ({"n_procs_from_temp": 6, "n_proc_created": 5, "cpu_percent": 4}, "T1204"),
        ({"disk_read_rate": 6, "disk_write_rate": 5, "cpu_percent": 4}, "T1486"),
        ({"hour_sin": 3, "cpu_percent": 2.5, "mem_percent": 2.2}, "T1078"),
        ({"n_listen_ports": 8, "mem_percent": 3, "n_procs": 3}, "T1571"),
        ({"disk_read_rate": 6, "cpu_percent": 4}, "T1005"),
        ({"mem_percent": 5, "n_procs": 4, "n_unique_names": 3}, None),
    ],
)
def test_explanation_rules_classify_scenarios(elevated, mitre):
    result = _explain_with(elevated)
    assert result["mitre"] == mitre
    assert len(result["top_features"]) == 3


@pytest.mark.parametrize(
    "elevated,mitre",
    [
        ({"n_procs_from_temp": 24.0, "n_proc_created": 3.2}, "T1204"),
        ({"n_procs_from_temp": 2.5, "n_proc_created": 10.0}, "T1059"),
        ({"n_listen_ports": 211.0, "n_unique_remote_ports": 56.0}, "T1571"),
        ({"n_listen_ports": 3.0, "n_unique_remote_ports": 56.0}, "T1046"),
    ],
)
def test_strongest_deviation_wins_regardless_of_rule_order(elevated, mitre):
    """Two rules can match at once - the one whose trigger deviates most must win."""
    assert _explain_with(elevated)["mitre"] == mitre


def test_attribution_ignores_error_share():
    """A feature can carry a huge z while contributing almost nothing to the error.

    This is what the port-scan run actually looked like: n_unique_remote_ports at z=56 held
    0.62% of the error while a near-constant feature held 76%. Classification must still
    see it.
    """
    error = np.full(len(FEATURES), 0.001)
    normalized = np.zeros(len(FEATURES))
    error[FEATURES.index("mem_percent")] = 100.0
    normalized[FEATURES.index("mem_percent")] = 1.0
    normalized[FEATURES.index("n_unique_remote_ports")] = 56.0

    result = explain(_FakeDetector(), error, normalized)
    assert result["mitre"] == "T1046"
    assert "n_unique_remote_ports" not in {f["name"] for f in result["top_features"]}
    assert result["drivers"][0]["name"] == "n_unique_remote_ports"


def test_weak_time_deviation_does_not_classify_as_odd_hours():
    """A z of 0.4 on hour_cos must not win over a z of 42 on the port count."""
    result = _explain_with({"n_unique_remote_ports": 42, "disk_write_rate": 1.0, "hour_cos": 0.4})
    assert result["threat"] != "Активность в нехарактерное время"


def test_below_normal_features_do_not_trigger_rules():
    result = _explain_with({"n_new_procs": -5, "n_proc_created": -4, "cpu_percent": -3})
    assert result["mitre"] is None
