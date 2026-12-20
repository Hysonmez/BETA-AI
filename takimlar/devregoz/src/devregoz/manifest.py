"""model/manifest.json: the single contract between the exported model and the code.

Every path is resolved relative to the team folder and must stay inside it. A manifest in
state "yayin" (release) must also carry training provenance, the test-set count, the observed
TIDL network header and a SHA256 list that covers every model file.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CLASSES = ["entegre", "usb_a", "ethernet", "pin_header", "buton", "dc_jak",
           "hdmi", "ses_jaki", "anahtar", "usb_b", "usb_c", "usb_micro", "sogutucu", "jumper"]
SCHEMA_VERSION = 2
OUTPUT_FORMATS = ("ti_dets_labels",)
DTYPES = ("float32", "uint8")
STATES = ("taslak", "yayin")
RELEASE_TRAINING_KEYS = ("seed", "epoch", "checkpoint_sha256", "kalibrasyon_listesi_sha256",
                         "veri_surumu", "pretrained_sha256")


class ManifestError(ValueError):
    """Raised for any manifest contract violation."""


@dataclass(frozen=True)
class Manifest:
    root: Path
    state: str
    model_id: str
    classes: List[str]
    input_name: Optional[str]
    input_size_px: int
    color: str
    dtype: str
    mean: Tuple[float, float, float]
    scale: Tuple[float, float, float]
    output_format: str
    output_names: Tuple[str, ...]
    onnx: Path
    prototxt: Optional[Path]
    artifacts: Path
    sha256_list: Optional[Path]
    eval_conf: float
    live_conf: float
    nms_iou: float
    max_det: int
    tidl_core: int
    tidl_tools: str
    c7x_firmware_version: str
    net_header: Optional[str]
    test_count: Optional[int]
    training: Dict[str, object]

    @property
    def num_classes(self) -> int:
        return len(self.classes)


def _req(d: dict, key: str, where: str):
    if not isinstance(d, dict) or key not in d:
        raise ManifestError(f"manifest: '{where}{key}' is missing")
    return d[key]


def _number(v, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ManifestError(f"manifest: '{where}' must be a finite number, got {v!r}")
    return float(v)


def _int(v, where: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ManifestError(f"manifest: '{where}' must be an integer, got {v!r}")
    return v


def _inside(root: Path, rel, where: str) -> Path:
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
        raise ManifestError(f"manifest: '{where}' must be a relative path, got {rel!r}")
    p = (root / rel).resolve()
    if p != root and root not in p.parents:
        raise ManifestError(f"manifest: '{where}' leaves the team folder: {rel}")
    return p


def _triple(v, where: str, positive: bool) -> Tuple[float, float, float]:
    if not isinstance(v, list) or len(v) != 3:
        raise ManifestError(f"manifest: '{where}' must be a list of 3 numbers")
    out = tuple(_number(x, f"{where}[{i}]") for i, x in enumerate(v))
    if positive and any(x <= 0 for x in out):
        raise ManifestError(f"manifest: '{where}' values must be > 0")
    return out  # type: ignore[return-value]


def parse(d: dict, root: Path) -> Manifest:
    root = Path(root).resolve()
    if _req(d, "schema_version", "") != SCHEMA_VERSION:
        raise ManifestError(f"manifest: schema_version must be {SCHEMA_VERSION}")
    state = _req(d, "durum", "")
    if state not in STATES:
        raise ManifestError(f"manifest: durum must be one of {STATES}")
    classes = _req(d, "classes", "")
    if classes != CLASSES:
        raise ManifestError(f"manifest: classes {classes} != expected {CLASSES}")
    inp, out = _req(d, "input", ""), _req(d, "output", "")
    files, th, tidl = _req(d, "files", ""), _req(d, "thresholds", ""), _req(d, "tidl", "")
    if _req(inp, "layout", "input.") != "NCHW":
        raise ManifestError("manifest: input.layout must be NCHW")
    size = _int(_req(inp, "size", "input."), "input.size")
    if size <= 0 or size % 32:
        raise ManifestError("manifest: input.size must be a positive multiple of 32")
    color = _req(inp, "color", "input.")
    if color not in ("BGR", "RGB"):
        raise ManifestError("manifest: input.color must be BGR or RGB")
    dtype = _req(inp, "dtype", "input.")
    if dtype not in DTYPES:
        raise ManifestError(f"manifest: input.dtype '{dtype}' not in {DTYPES}")
    mean = _triple(_req(inp, "mean", "input."), "input.mean", positive=False)
    scale = _triple(_req(inp, "scale", "input."), "input.scale", positive=True)
    if dtype == "uint8" and (mean != (0.0, 0.0, 0.0) or scale != (1.0, 1.0, 1.0)):
        raise ManifestError("manifest: uint8 input allows only mean=0 and scale=1 (identity)")
    fmt = _req(out, "format", "output.")
    if fmt not in OUTPUT_FORMATS:
        raise ManifestError(f"manifest: output.format '{fmt}' not in {OUTPUT_FORMATS}")
    names = tuple(_req(out, "names", "output."))
    if fmt == "ti_dets_labels" and names != ("dets", "labels"):
        raise ManifestError("manifest: ti_dets_labels needs output.names ['dets', 'labels']")
    if _req(out, "box_space", "output.") != "input":
        raise ManifestError("manifest: output.box_space must be 'input' (model pixel space)")
    eval_conf = _number(_req(th, "eval_conf", "thresholds."), "thresholds.eval_conf")
    live_conf = _number(_req(th, "live_conf", "thresholds."), "thresholds.live_conf")
    nms_iou = _number(_req(th, "nms_iou", "thresholds."), "thresholds.nms_iou")
    max_det = _int(_req(th, "max_det", "thresholds."), "thresholds.max_det")
    if not (0.0 < eval_conf <= live_conf <= 1.0) or not (0.0 < nms_iou < 1.0) or max_det <= 0:
        raise ManifestError("manifest: need 0 < eval_conf <= live_conf <= 1, 0 < nms_iou < 1, max_det > 0")
    core = _int(_req(tidl, "core_number", "tidl."), "tidl.core_number")
    if core not in (1, 2):
        raise ManifestError("manifest: tidl.core_number is 1-based and must be 1 or 2")
    test = _req(d, "test_set", "")
    count = test.get("count")
    if count is not None and (_int(count, "test_set.count") <= 0 or count > 500):
        raise ManifestError("manifest: test_set.count must be 1..500")
    training = dict(_req(d, "egitim", ""))
    m = Manifest(
        root=root, state=state, model_id=str(_req(d, "model_id", "")), classes=list(classes),
        input_name=inp.get("name"), input_size_px=size, color=color, dtype=dtype, mean=mean,
        scale=scale, output_format=fmt, output_names=names,
        onnx=_inside(root, _req(files, "onnx", "files."), "files.onnx"),
        prototxt=_inside(root, files["prototxt"], "files.prototxt") if files.get("prototxt") else None,
        artifacts=_inside(root, _req(files, "artifacts", "files."), "files.artifacts"),
        sha256_list=_inside(root, files["sha256"], "files.sha256") if files.get("sha256") else None,
        eval_conf=eval_conf, live_conf=live_conf, nms_iou=nms_iou, max_det=max_det, tidl_core=core,
        tidl_tools=str(_req(tidl, "tools", "tidl.")),
        c7x_firmware_version=str(_req(tidl, "c7x_firmware_version", "tidl.")),
        net_header=tidl.get("net_header"), test_count=count, training=training,
    )
    if state == "yayin":
        missing = [k for k in RELEASE_TRAINING_KEYS if training.get(k) in (None, "")]
        if missing:
            raise ManifestError(f"manifest: release needs egitim fields {missing}")
        if not m.input_name or count is None or not m.net_header or m.sha256_list is None or m.prototxt is None:
            raise ManifestError("manifest: release needs input.name, test_set.count, tidl.net_header, "
                                "files.prototxt and files.sha256")
    return m


def load(path: Path) -> Manifest:
    path = Path(path).resolve()
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ManifestError(f"manifest unreadable: {path}: {e}") from e
    if not isinstance(d, dict):
        raise ManifestError("manifest: top level must be an object")
    return parse(d, path.parent.parent)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sha256_list(path: Path) -> Dict[str, str]:
    """Parse `sha256sum` output lines: '<64 hex>  <relative path>'."""
    out: Dict[str, str] = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        digest = parts[0].lower()
        if len(parts) != 2 or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ManifestError(f"{path}:{n}: expected '<sha256>  <path>'")
        out[parts[1].strip().lstrip("*")] = digest
    return out


def verify_files(m: Manifest, require_artifacts: bool = True) -> List[str]:
    """Check that every model file exists and matches its SHA256. Returns the verified paths.

    require_artifacts=False is only for CPU comparison runs of an exported ONNX (U05/B04).
    """
    if not m.onnx.is_file():
        raise ManifestError(f"model file missing: {m.onnx}")
    if m.prototxt is not None and not m.prototxt.is_file():
        raise ManifestError(f"prototxt missing: {m.prototxt}")
    nets = sorted(m.artifacts.glob("*_tidl_net.bin")) if m.artifacts.is_dir() else []
    ios = sorted(m.artifacts.glob("*_tidl_io_*.bin")) if m.artifacts.is_dir() else []
    if require_artifacts and (not nets or not ios):
        raise ManifestError(f"TIDL artifacts incomplete in {m.artifacts} (need *_tidl_net.bin and *_tidl_io_*.bin)")
    if m.sha256_list is None:
        if m.state == "yayin":
            raise ManifestError("release manifest has no files.sha256")
        return []
    listed = read_sha256_list(m.sha256_list)
    model_dir = m.sha256_list.parent
    expected = {m.onnx, *nets, *ios} | ({m.prototxt} if m.prototxt else set())
    for p in expected:
        rel = p.relative_to(model_dir).as_posix()
        if rel not in listed:
            raise ManifestError(f"{rel} is not listed in {m.sha256_list.name}")
    checked = []
    for rel, digest in sorted(listed.items()):
        p = _inside(model_dir.resolve(), rel, f"{m.sha256_list.name}:{rel}")
        if not p.is_file():
            raise ManifestError(f"listed file missing: {rel}")
        if sha256_file(p) != digest:
            raise ManifestError(f"SHA256 mismatch: {rel}")
        checked.append(rel)
    return checked


def tidl_net_header(net_bin: Path) -> str:
    """First 4 bytes of a *_tidl_net.bin as little-endian hex (firmware/tools version tag)."""
    raw = Path(net_bin).read_bytes()[:4]
    if len(raw) != 4:
        raise ManifestError(f"{net_bin} is shorter than 4 bytes")
    return f"0x{int.from_bytes(raw, 'little'):08x}"
