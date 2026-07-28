"""Safe anomaly scenarios for testing the detector.

Every scenario runs against this machine only - loopback sockets, local processes,
local files. Nothing is sent to or scanned on any external host.

Scenario magnitudes are calibrated against the 24h baseline actually collected on this
host, so each one lands clearly above the normal range rather than inside it:

    n_conns_established   median  28, max 208   -> portscan holds ~700
    n_proc_created        median   3, max 280   -> procburst launches 200 per window
    n_procs_from_temp     median   0, max   5   -> tempexec launches 25
    disk_read_rate        median 0.01 MB/s, max 107 MB/s -> diskscan reads in parallel
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

LABELS_PATH = "reports/labels.json"


def _record(scenario, t_start, t_end):
    os.makedirs(os.path.dirname(LABELS_PATH), exist_ok=True)
    labels = []
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, encoding="utf-8") as fh:
            labels = json.load(fh)
    labels.append({"scenario": scenario, "t_start": int(t_start), "t_end": int(t_end)})
    with open(LABELS_PATH, "w", encoding="utf-8") as fh:
        json.dump(labels, fh, ensure_ascii=False, indent=2)
    print(f"labeled {scenario}: {int(t_end - t_start)}s -> {LABELS_PATH}")


def portscan(targets=350, duration=180):
    """Hold many simultaneous connections across many ports.

    Windows does not count loopback bytes in net_io_counters, but it does report loopback
    sockets in net_connections - so the connection-cardinality features are what move here.
    """
    start = time.time()
    servers, sockets = [], []
    for _ in range(targets):
        server = socket.socket()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        servers.append(server)

    for server in servers:
        client = socket.socket()
        try:
            client.connect(server.getsockname())
            sockets.append(client)
            sockets.append(server.accept()[0])
        except OSError:
            client.close()

    print(f"holding {len(sockets) // 2} connections for {duration}s", flush=True)
    time.sleep(duration)
    for sock in sockets + servers:
        sock.close()
    _record("portscan", start, time.time())


def procburst(waves=3, per_wave=200, lifetime=25, gap=60):
    """Waves of new processes that outlive the sampling window.

    Processes must stay alive longer than the collector tick: snapshot polling cannot see
    a process that starts and exits between two polls. Event 4688 catches those too.
    """
    start = time.time()
    children = []
    for wave in range(waves):
        for i in range(per_wave):
            children.append(_spawn_waiter(f"UebaSim{wave}_{i}", lifetime))
        print(f"wave {wave + 1}/{waves}: {per_wave} processes alive for {lifetime}s", flush=True)
        time.sleep(gap)
    for child in children:
        child.wait()
    _record("procburst", start, time.time())


def _spawn_waiter(signal_name, lifetime, executable=None):
    # waitfor refuses a signal name another instance already waits on, so each gets its own
    if sys.platform == "win32":
        command = [executable or "waitfor", "/t", str(lifetime), signal_name]
    else:
        command = ["/bin/sh", "-c", f"sleep {lifetime}"]
    return subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def tempexec(count=25, lifetime=30, rounds=4, gap=45):
    """Run executables from %TEMP% - the profile of a dropper unpacking its payload.

    Copies a signed system binary rather than fetching anything: the point is the launch
    location, not the contents.
    """
    if sys.platform != "win32":
        raise SystemExit("tempexec is Windows-only")
    start = time.time()
    source = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "waitfor.exe")
    staged = os.path.join(tempfile.gettempdir(), "ueba_sim_payload.exe")
    shutil.copy2(source, staged)
    print(f"staged {staged}", flush=True)

    try:
        for round_no in range(rounds):
            children = [
                _spawn_waiter(f"UebaTemp{round_no}_{i}", lifetime, executable=staged)
                for i in range(count)
            ]
            print(f"round {round_no + 1}/{rounds}: {count} launches from %TEMP%", flush=True)
            time.sleep(gap)
            for child in children:
                child.wait()
    finally:
        for _ in range(5):
            try:
                os.remove(staged)
                break
            except OSError:
                time.sleep(1)
    _record("tempexec", start, time.time())


def diskscan(duration=180, threads=8):
    """Read many uncached files in parallel - mass file access profile.

    Re-reading one file would be served from the page cache and never reach the disk
    counters, so this walks wide directories and reads each file once.
    """
    start = time.time()
    roots = [
        os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32"),
        os.environ.get("ProgramFiles", r"C:\Program Files"),
        os.path.expanduser("~"),
    ]
    files = []
    for root in roots:
        for dirpath, _, filenames in os.walk(root):
            for name in filenames:
                files.append(os.path.join(dirpath, name))
            if len(files) > 60000:
                break
        if len(files) > 60000:
            break
    print(f"found {len(files)} files, reading with {threads} threads for {duration}s", flush=True)

    read_bytes = [0] * threads
    deadline = start + duration

    def worker(index):
        for path in files[index::threads]:
            if time.time() > deadline:
                return
            try:
                with open(path, "rb") as fh:
                    read_bytes[index] += len(fh.read(8 << 20))
            except OSError:
                continue

    workers = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(threads)]
    for worker_thread in workers:
        worker_thread.start()
    for worker_thread in workers:
        worker_thread.join(timeout=duration + 30)

    total = sum(read_bytes) / (1 << 20)
    elapsed = time.time() - start
    print(f"read {total:.0f} MB in {elapsed:.0f}s ({total / elapsed:.0f} MB/s)", flush=True)
    _record("diskscan", start, time.time())


SCENARIOS = {
    "portscan": portscan,
    "procburst": procburst,
    "tempexec": tempexec,
    "diskscan": diskscan,
}


def run(name):
    if name not in SCENARIOS:
        raise SystemExit(f"unknown scenario {name!r}, choose from {', '.join(SCENARIOS)}")
    print(f"running scenario {name} (localhost only)...", flush=True)
    SCENARIOS[name]()


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "portscan")
