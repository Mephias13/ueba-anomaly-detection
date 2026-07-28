import ctypes
import ipaddress
import json
import math
import os
import sqlite3
import sys
import time

import psutil

from .winlog import check as check_winlog
from .winlog import process_features, read_process_creations

FEATURES = [
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "n_procs",
    "n_new_procs",
    "n_unique_names",
    "n_proc_created",
    "n_unique_images",
    "n_procs_from_temp",
    "n_conns_established",
    "n_unique_remote_ips",
    "n_unique_remote_ports",
    "n_listen_ports",
    "n_external_ips",
    "bytes_sent_rate",
    "bytes_recv_rate",
    "packets_sent_rate",
    "packets_recv_rate",
    "cpu_percent",
    "mem_percent",
    "disk_read_rate",
    "disk_write_rate",
]

COUNT_FEATURES = {
    "n_procs",
    "n_new_procs",
    "n_unique_names",
    "n_proc_created",
    "n_unique_images",
    "n_procs_from_temp",
    "n_conns_established",
    "n_unique_remote_ips",
    "n_unique_remote_ports",
    "n_listen_ports",
    "n_external_ips",
    "bytes_sent_rate",
    "bytes_recv_rate",
    "packets_sent_rate",
    "packets_recv_rate",
    "disk_read_rate",
    "disk_write_rate",
}

GAP_SECONDS = 300


def connect(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS samples (ts INTEGER PRIMARY KEY, data TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS scores (
            ts INTEGER PRIMARY KEY, score REAL NOT NULL,
            is_anomaly INTEGER NOT NULL, explanation TEXT
        );
        CREATE TABLE IF NOT EXISTS runs (ts INTEGER NOT NULL, event TEXT NOT NULL);
        """
    )
    db.commit()
    return db


def log_run(db, event):
    db.execute("INSERT INTO runs (ts, event) VALUES (?, ?)", (int(time.time()), event))
    db.commit()


def write_sample(db, ts, row):
    db.execute(
        "INSERT OR REPLACE INTO samples (ts, data) VALUES (?, ?)",
        (ts, json.dumps(row)),
    )
    db.commit()


def keep_awake(enable=True):
    if sys.platform != "win32":
        return False
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED if enable else ES_CONTINUOUS
    try:
        return ctypes.windll.kernel32.SetThreadExecutionState(flags) != 0
    except (AttributeError, OSError):
        return False


def _is_external(host):
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return not (addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast)


class Sampler:
    """Aggregates host telemetry into one numeric vector per window.

    Only counts and rates are produced - process names and remote addresses are used
    to compute cardinalities and never leave this class. See README, privacy section.
    """

    def __init__(self):
        psutil.cpu_percent()
        self.prev_t = time.time()
        self.prev_net = psutil.net_io_counters()
        self.prev_disk = psutil.disk_io_counters()
        self.prev_procs, self.live_names = self._snapshot()
        self.new_procs = 0

    def _snapshot(self):
        keys, names = set(), set()
        for proc in psutil.process_iter(["pid", "name", "create_time"]):
            try:
                info = proc.info
                keys.add((info["pid"], info["create_time"]))
                if info["name"]:
                    names.add(info["name"])
            except (psutil.NoSuchProcess, psutil.AccessDenied, KeyError):
                continue
        return keys, names

    def tick(self):
        """Poll processes and accumulate what a once-per-window snapshot would miss.

        Costs ~1.4 ms, so a 2-second tick is 0.07% of one core. Processes shorter than
        the tick are still invisible - the 4688 features cover those.
        """
        procs, names = self._snapshot()
        self.new_procs += len(procs - self.prev_procs)
        self.prev_procs = procs
        self.live_names = names

    def sample(self):
        now = time.time()
        dt = max(now - self.prev_t, 1e-6)
        local = time.localtime(now)
        hour = local.tm_hour + local.tm_min / 60.0

        self.tick()
        procs, names = self.prev_procs, self.live_names
        new_procs = self.new_procs
        self.new_procs = 0

        established = 0
        listening = 0
        remote_ips = set()
        remote_ports = set()
        try:
            conns = psutil.net_connections(kind="inet")
        except (psutil.AccessDenied, OSError):
            conns = []
        for conn in conns:
            if conn.status == psutil.CONN_LISTEN:
                listening += 1
            elif conn.status == psutil.CONN_ESTABLISHED:
                established += 1
            if conn.raddr:
                remote_ips.add(conn.raddr.ip)
                remote_ports.add(conn.raddr.port)

        net = psutil.net_io_counters()
        disk = psutil.disk_io_counters()
        prev_disk = self.prev_disk

        row = {
            "hour_sin": math.sin(2 * math.pi * hour / 24.0),
            "hour_cos": math.cos(2 * math.pi * hour / 24.0),
            "is_weekend": float(local.tm_wday >= 5),
            "n_procs": float(len(procs)),
            "n_new_procs": float(new_procs),
            "n_unique_names": float(len(names)),
            **process_features(read_process_creations(self.prev_t)),
            "n_conns_established": float(established),
            "n_unique_remote_ips": float(len(remote_ips)),
            "n_unique_remote_ports": float(len(remote_ports)),
            "n_listen_ports": float(listening),
            "n_external_ips": float(sum(1 for ip in remote_ips if _is_external(ip))),
            "bytes_sent_rate": (net.bytes_sent - self.prev_net.bytes_sent) / dt,
            "bytes_recv_rate": (net.bytes_recv - self.prev_net.bytes_recv) / dt,
            "packets_sent_rate": (net.packets_sent - self.prev_net.packets_sent) / dt,
            "packets_recv_rate": (net.packets_recv - self.prev_net.packets_recv) / dt,
            "cpu_percent": psutil.cpu_percent(),
            "mem_percent": psutil.virtual_memory().percent,
            "disk_read_rate": 0.0,
            "disk_write_rate": 0.0,
        }
        if disk is not None and prev_disk is not None:
            row["disk_read_rate"] = (disk.read_bytes - prev_disk.read_bytes) / dt
            row["disk_write_rate"] = (disk.write_bytes - prev_disk.write_bytes) / dt

        self.prev_t = now
        self.prev_net = net
        self.prev_disk = disk
        return int(now), {k: max(v, 0.0) if k in COUNT_FEATURES else v for k, v in row.items()}


def wait_window(sampler, interval, tick):
    """Sleep out one window, polling processes every `tick` seconds.

    Both collect and detect must use this: n_new_procs accumulates across ticks, so a loop
    that only sleeps produces a systematically smaller value than one that ticks. Measured
    on this host, skipping the tick during detection halved n_new_procs relative to the
    4688 count - the model would then score a feature it was never trained on.
    """
    deadline = time.time() + interval
    while time.time() < deadline - tick:
        time.sleep(tick)
        sampler.tick()
    time.sleep(max(deadline - time.time(), 0))


def collect(db_path, interval=60, tick=2.0, limit=None, verbose=True):
    ok, message = check_winlog()
    if not ok:
        raise SystemExit(f"события 4688 недоступны, сбор не начат: {message}")
    if verbose:
        print(message, flush=True)
    db = connect(db_path)
    keep_awake(True)
    log_run(db, "collect_start")
    sampler = Sampler()
    written = 0
    failures = 0
    try:
        while limit is None or written < limit:
            wait_window(sampler, interval, tick)
            try:
                ts, row = sampler.sample()
            except Exception as exc:
                # A 24h collection must survive a transient failure - one bad PowerShell
                # call or unreadable process must not throw away hours of data.
                failures += 1
                print(f"[{time.strftime('%H:%M:%S')}] окно пропущено ({exc}); всего пропусков: {failures}",
                      flush=True)
                continue
            write_sample(db, ts, row)
            written += 1
            if verbose:
                print(
                    f"[{time.strftime('%H:%M:%S')}] sample #{written} "
                    f"procs={row['n_procs']:.0f} new={row['n_new_procs']:.0f} "
                    f"conns={row['n_conns_established']:.0f} ext_ips={row['n_external_ips']:.0f}",
                    flush=True,
                )
    except KeyboardInterrupt:
        pass
    finally:
        log_run(db, "collect_stop")
        keep_awake(False)
        db.close()
    return written
