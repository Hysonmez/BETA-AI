import json
import logging
import os
import time
from pathlib import Path

log = logging.getLogger("plakaoku")
tidlProvider = "TIDLExecutionProvider"


def tidlAvailable():
    import onnxruntime as ort
    return tidlProvider in ort.get_available_providers()


def modelInfo(folder):
    return json.loads((Path(folder) / "hazirlik.json").read_text(encoding="utf-8"))


def compiled(folder):
    return (Path(folder) / "model.onnx").exists() and any((Path(folder) / "artifacts").glob("*_tidl_net.bin"))


def graphOptimization(folder):
    found = Path(folder) / "artifacts" / "ortOptions.json"
    return json.loads(found.read_text(encoding="utf-8")).get("graphOptimization", "all") if found.exists() else "all"


def sessionOptions(threads, optimization="all"):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    if optimization == "disable": opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return opts


def cpuSession(folder, threads=4):
    import onnxruntime as ort
    return ort.InferenceSession(str(Path(folder) / "model.onnx"), sessionOptions(threads), providers=["CPUExecutionProvider"])


def tidlSession(folder, core=1):
    import onnxruntime as ort
    folder = Path(folder)
    if not tidlAvailable(): raise RuntimeError(f"{tidlProvider} yok: t3-gem-o1-edgeai kurulu değil ya da /opt/t3-edgeai-env yüklenmedi")
    if not compiled(folder): raise RuntimeError(f"{folder / 'artifacts'}: derlenmiş TIDL ağı (*_tidl_net.bin) yok")
    tidl = {"tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", "null"), "artifacts_folder": str(folder / "artifacts"), "core_number": int(core), "debug_level": 0}
    sess = ort.InferenceSession(str(folder / "model.onnx"), providers=[tidlProvider, "CPUExecutionProvider"], provider_options=[tidl, {}],
                                sess_options=sessionOptions(1, graphOptimization(folder)))
    if tidlProvider not in sess.get_providers(): raise RuntimeError(f"{folder.name}: oturum {tidlProvider} olmadan kuruldu ({sess.get_providers()})")
    return sess


def openSession(folder, engine="auto", core=1, threads=4, attempts=5, waitSec=3.0, sleep=time.sleep):
    if engine == "cpu" or (engine == "auto" and not (tidlAvailable() and compiled(folder))): return cpuSession(folder, threads), "cpu"
    for attempt in range(1, attempts + 1):
        try:
            return tidlSession(folder, core), "tidl"
        except Exception as ex:
            log.warning(f"{Path(folder).name}: C7x (TIDL) oturumu açılamadı ({attempt}/{attempts}): {ex}")
            if attempt < attempts: sleep(waitSec)
    if engine == "tidl": raise RuntimeError(f"{Path(folder).name}: C7x (TIDL) oturumu {attempts} denemede açılamadı")
    log.warning(f"{Path(folder).name}: işlemciye (CPU) düşülüyor; sonuçlar hızlandırıcısız ölçülecek")
    return cpuSession(folder, threads), "cpu"
