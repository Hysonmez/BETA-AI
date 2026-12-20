"""Salt okunur ortam envanteri. Model oturumu açmaz, SDK betiği çalıştırmaz."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module, metadata
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess

from src.infrastructure.inference.contract import DEFAULT_ARTIFACTS, METADATA, MODEL, PREPROCESSING, ROOT
from src.infrastructure.inference.platform_info import detect_platform


SDK_PACKAGES = ("t3-gem-o1-edgeai", "t3-edgeai-dev", "arm-tidl-j722s", "t3-onnxruntime")
SDK_ENV_FILE = Path("/opt/t3-edgeai-env")
ENV_NAMES = (
    "VIRTUAL_ENV", "LD_LIBRARY_PATH", "PYTHONPATH", "PATH", "SOC", "TIDL_TOOLS_PATH",
    "TAKIM_DIZINI", "TEST_SETI", "CIKTI_DIZINI",
    "RAD_SENTINEL_PROVIDER", "RAD_SENTINEL_ARTIFACTS",
)


def _os_version(system: str) -> str | None:
    if system == "Linux":
        try:
            release = platform.freedesktop_os_release()
        except OSError:
            return None
        return f"{release.get('ID', '')} {release.get('VERSION_ID', '')}".strip() or None
    if system == "Windows":
        return platform.version()
    if system == "Darwin":
        return platform.mac_ver()[0] or None
    return None


def _available_memory(system: str) -> int | None:
    if system == "Linux":
        try:
            info = Path("/proc/meminfo").read_text(encoding="ascii")
        except (OSError, UnicodeError):
            return None
        match = re.search(r"^MemAvailable:\s+(\d+)\s+kB$", info, re.MULTILINE)
        return int(match[1]) * 1024 if match else None
    if system == "Windows" and os.name == "nt":
        import ctypes

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                ("total_phys", ctypes.c_uint64), ("avail_phys", ctypes.c_uint64),
                ("other_counters", ctypes.c_uint64 * 5),
            ]

        status = MemoryStatusEx()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.avail_phys
    return None


def _version(value: object) -> str | None:
    # Serbest metin, yerel dosya yolu veya paket kaynağı rapora taşınmasın.
    if isinstance(value, str) and re.fullmatch(r"[0-9][A-Za-z0-9.+:~_-]{0,99}", value):
        return value
    return None


def _python_packages() -> dict[str, str | None]:
    packages = {}
    for name in ("numpy", "onnxruntime"):
        try:
            packages[name] = _version(metadata.version(name))
        except (metadata.PackageNotFoundError, OSError, UnicodeError):
            packages[name] = None
    return packages


def _sdk_packages(system: str) -> dict[str, str | None] | None:
    """Sorgulanamıyorsa None, tekil eksik paketlerde sürüm None döner."""
    if system != "Linux":
        return None
    try:
        result = subprocess.run(
            ["/usr/bin/dpkg-query", "-W", r"-f=${Package}\t${db:Status-Status}\t${Version}\n",
             *SDK_PACKAGES],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", timeout=5, check=False,
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        return None
    # Kod 1, paketlerin yalnız bir bölümü kurulu olduğunda da dönebilir.
    if result.returncode not in (0, 1):
        return None
    versions = dict.fromkeys(SDK_PACKAGES)
    for line in result.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[0] in versions and parts[1] == "installed":
            versions[parts[0]] = _version(parts[2])
    return versions


def _onnxruntime() -> dict:
    probe = {"imported": False, "version": None, "available_providers": None}
    # İsteğe bağlı yerel eklentinin yükleme tanıları kullanıcı yolları içerebilir.
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        try:
            ort = import_module("onnxruntime")
            probe["imported"] = True
            probe["version"] = _version(getattr(ort, "__version__", None))
            probe["available_providers"] = list(ort.get_available_providers())
        except Exception:
            # Paket veya bağımlı paylaşımlı kitaplık yoksa diğer kontroller sürer.
            pass
    return probe


def _artifacts(override: Path | None) -> dict:
    source = "argument"
    if override is None:
        configured = os.environ.get("RAD_SENTINEL_ARTIFACTS", "")
        if not configured.strip():
            configured = None
        source = "environment" if configured else "default"
        override = Path(configured) if configured else DEFAULT_ARTIFACTS
    directory = ROOT / override
    report = {"source": source, "path": override.as_posix() if source == "default" else None}
    try:
        report["exists"] = directory.is_dir()
        report["nonempty"] = report["exists"] and any(directory.iterdir())
    except OSError:
        report.setdefault("exists", None)
        report["nonempty"] = None
    return report


def _file_exists(path: Path) -> bool | None:
    try:
        return path.is_file()
    except OSError:
        return None


def collect_report(artifacts: Path | None = None) -> dict:
    """Eksik veya sorgulanamayan bilgileri tahmin etmeden raporlar."""
    device = detect_platform()
    system = device["system"]
    try:
        usage = shutil.disk_usage(ROOT)
    except OSError:
        usage = None
    return {
        "status": "inspected",
        "platform": device,
        "os_version": _os_version(system),
        "kernel_release": platform.release(),
        "available_memory_bytes": _available_memory(system),
        "disk_free_bytes": usage.free if usage else None,
        "disk_total_bytes": usage.total if usage else None,
        "python_version": platform.python_version(),
        "python_packages": _python_packages(),
        "onnxruntime": _onnxruntime(),
        "sdk_packages": _sdk_packages(system),
        "sdk_env_file_exists": _file_exists(SDK_ENV_FILE) if system == "Linux" else None,
        "environment_present": {name: name in os.environ for name in ENV_NAMES},
        "files": {
            path.as_posix(): _file_exists(ROOT / path)
            for path in (MODEL, METADATA, PREPROCESSING)
        },
        "artifacts": _artifacts(artifacts),
        "o1_compatibility_verified": False,
        "tidl_execution_verified": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--artifacts", type=Path, help="TIDL artifact dizini")
    parser.add_argument("--require-o1", action="store_true",
                        help="Gemstone O1 tanınmadıysa 1 döndür")
    args = parser.parse_args(argv)
    report = collect_report(args.artifacts)
    report["o1_required"] = args.require_o1
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return int(args.require_o1 and not report["platform"]["is_o1"])


if __name__ == "__main__":
    raise SystemExit(main())
