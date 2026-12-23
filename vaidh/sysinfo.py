"""Hardware / memory / timing helpers for the Task 5 measurements (Linux, macOS, Windows best-effort)."""
from __future__ import annotations

import os
import platform
import statistics
import sys


def rss_mib() -> float | None:
    """Current resident memory of THIS process in MiB (psutil if installed, else /proc, else None)."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except Exception:
        pass
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def peak_rss_mib() -> float | None:
    try:
        import resource
        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return v / 2**20 if sys.platform == "darwin" else v / 1024      # macOS reports bytes, Linux KiB
    except Exception:
        return None


def hardware() -> dict:
    cpu = platform.processor() or ""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            cpu = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), cpu)
    except OSError:
        pass
    ram = None
    try:
        import psutil
        ram = psutil.virtual_memory().total / 2**30
    except Exception:
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                ram = int(next(l for l in f if l.startswith("MemTotal")).split()[1]) / 2**20
        except Exception:
            pass
    gpu = "none used"
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return {"cpu": cpu or "unknown", "logical_cores": os.cpu_count(), "ram_gib": round(ram, 1) if ram else None,
            "gpu": gpu, "os": platform.platform(), "python": platform.python_version()}


def summarize_ms(samples: list[float]) -> dict:
    s = sorted(samples)
    return {"n": len(s), "mean_ms": round(statistics.mean(s), 2), "median_ms": round(statistics.median(s), 2),
            "min_ms": round(s[0], 2), "max_ms": round(s[-1], 2),
            "p90_ms": round(s[min(len(s) - 1, int(0.9 * len(s)))], 2)}
