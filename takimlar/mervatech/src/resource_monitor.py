import os
import time
import platform
from pathlib import Path


class ResourceMonitor:
    def __init__(self):
        self.start_wall = time.perf_counter()
        self.start_cpu = time.process_time()

    def measure(self):
        elapsed = time.perf_counter() - self.start_wall
        cpu_time = time.process_time() - self.start_cpu

        cpu_percent = (
            100 * cpu_time / elapsed
            if elapsed > 0 else 0.0
        )

        ram_mb = None
        peak_ram_mb = None

        status = Path("/proc/self/status")

        if status.exists():
            for line in status.read_text().splitlines():
                if line.startswith("VmRSS:"):
                    ram_mb = int(line.split()[1]) / 1024

                elif line.startswith("VmHWM:"):
                    peak_ram_mb = int(line.split()[1]) / 1024

        return {
            "architecture": platform.machine(),
            "platform": platform.system(),
            "logical_cores": os.cpu_count(),
            "elapsed_seconds": round(elapsed, 3),
            "cpu_time_seconds": round(cpu_time, 6),
            "cpu_percent": round(cpu_percent, 3),
            "ram_mb": ram_mb,
            "peak_ram_mb": peak_ram_mb
        }
