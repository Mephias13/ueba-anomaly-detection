"""Windows Security log (event 4688, process creation) as three numeric features.

Requires an elevated process and the "Audit Process Creation" policy enabled:

    auditpol /set /subcategory:"{0CCE922B-69AE-11D9-BED3-505054503030}" /success:enable

Only counts leave this module - image paths are used to compute cardinalities and the
"launched from a temp directory" tally, and are never stored. See README, privacy section.
"""

import json
import os
import subprocess
import sys
import time

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "read_4688.ps1")

WINLOG_FEATURES = ["n_proc_created", "n_unique_images", "n_procs_from_temp"]

TEMP_MARKERS = ("\\temp\\", "\\downloads\\", "\\appdata\\roaming\\", "\\programdata\\")


class EventLogUnavailable(RuntimeError):
    pass


def read_process_creations(since_ts, timeout=25):
    # Well under the 60s window: a hung query must not push the next sample past its slot.
    """Return image paths of processes created since `since_ts` (unix seconds)."""
    if sys.platform != "win32":
        raise EventLogUnavailable("Security event log is Windows-only")
    result = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            SCRIPT,
            "-SinceUnix",
            str(int(since_ts)),
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise EventLogUnavailable(result.stderr.strip() or "reading the Security log failed")
    output = result.stdout.strip()
    if not output:
        return []
    data = json.loads(output)
    if isinstance(data, str):
        return [data]
    return [p for p in data if p]


def process_features(paths):
    lowered = [p.lower() for p in paths]
    return {
        "n_proc_created": float(len(lowered)),
        "n_unique_images": float(len(set(lowered))),
        "n_procs_from_temp": float(
            sum(1 for p in lowered if any(marker in p for marker in TEMP_MARKERS))
        ),
    }


def can_read_security_log():
    """A filtered query returns 'no events' even when access is denied, so probe unfiltered."""
    result = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "try { $null = Get-WinEvent -LogName Security -MaxEvents 1 -ErrorAction Stop } "
            "catch { [Console]::Error.WriteLine($_.Exception.Message); exit 2 }",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result.returncode == 0, result.stderr.strip()


def check():
    """Diagnose whether 4688 collection will work. Returns (ok, message)."""
    if sys.platform != "win32":
        return False, "не Windows - события 4688 недоступны"

    readable, error = can_read_security_log()
    if not readable:
        return False, (
            f"нет доступа к журналу Security ({error or 'отказано'}). Запустите PowerShell "
            "от имени администратора и повторите: python -m ueba check"
        )

    started = time.time()
    try:
        paths = read_process_creations(time.time() - 300)
    except EventLogUnavailable as exc:
        return False, f"журнал недоступен: {exc}"
    elapsed = time.time() - started
    if not paths:
        return False, (
            "доступ к журналу есть, но событий 4688 за последние 5 минут нет - аудит создания "
            "процессов выключен. Включите его от имени администратора:\n"
            '  auditpol /set /subcategory:"{0CCE922B-69AE-11D9-BED3-505054503030}" /success:enable'
        )
    stats = process_features(paths)
    return True, (
        f"OK: за 5 минут {stats['n_proc_created']:.0f} запусков, "
        f"{stats['n_unique_images']:.0f} уникальных образов, "
        f"{stats['n_procs_from_temp']:.0f} из временных каталогов "
        f"(чтение заняло {elapsed:.1f} с)"
    )
