"""Kart kimliği için T3 Linux aygıt ağacını salt okunur denetler."""

from pathlib import Path
import platform


def _property(root: Path, name: str) -> list[str]:
    try:
        raw = (root / name).read_bytes()
    except OSError:
        return []
    return raw.rstrip(b"\0").decode("ascii", errors="replace").split("\0")


def detect_platform(device_tree: Path = Path("/proc/device-tree")) -> dict:
    system, machine = platform.system(), platform.machine().lower()
    arm = machine in ("aarch64", "arm64")
    linux = system == "Linux"
    compatible = _property(device_tree, "compatible") if linux and arm else []
    models = _property(device_tree, "model") if linux and arm else []
    model = "T3 Gemstone O1 Obsidian" in models
    soc = "ti,j722s" in compatible
    board = "obsidian,am67a-t3-gem-o1" in compatible
    is_o1 = linux and arm and model and board and soc
    if is_o1:
        environment = "gemstone_o1"
    elif linux and machine in ("x86_64", "amd64"):
        environment = "linux_cpu_reference"
    elif system in ("Darwin", "Windows"):
        environment = "pc_development"
    else:
        environment = "unsupported"
    return {
        "system": system, "machine": machine, "is_o1": is_o1,
        "environment": environment, "model_recognized": model,
        "soc_recognized": soc, "board_recognized": board,
    }
