"""Tek çalışma zamanı oturumunun sınırlı, bellekte tutulan görünümü."""

from collections import deque
from dataclasses import asdict
from threading import Event, Lock, Thread

from runtime.benchmark import _summary
from runtime.config import RuntimeConfig
from runtime.runner import model_info, run_stream
from src.application.inference_orchestrator import ClassificationResult, StreamError, StreamStats
from src.infrastructure.inference.contract import CPU_PROVIDER

from .sources import ObservedSource, Session, open_source


class DashboardState:
    def __init__(self, engine, *, mode="local"):
        self._engine = engine
        self._model = model_info(engine)
        board = self._model["platform"]["is_o1"]
        if mode == "device" and not board:
            raise RuntimeError("DEVICE için doğrulanmış Gemstone O1 kimliği gerekli.")
        if mode not in ("local", "device") or (mode == "local" and engine.providers != (CPU_PROVIDER,)):
            raise ValueError("Yerel mod yalnızca CPU kullanır. TIDL için --mode device gereklidir.")
        self.mode = mode
        self._lock = Lock()
        self._controls = Lock()
        self._stop = Event()
        self._worker = None
        self._closed = False
        self._reset()

    def _reset(self):
        self._history = deque(maxlen=120)
        self._events = deque(maxlen=50)
        self._stats = StreamStats()
        self._source_id = None
        self._stage = "idle"
        self._error = None
        self._settings = None
        self._model["timed_tidl_subgraphs"] = None

    def start(self, body: dict, *, warmup: int = 0) -> dict:
        cfg = Session.parse(body)
        with self._controls, self._lock:
            if self._closed or self._stage == "running":
                raise RuntimeError("Önce açık akışı durdurun.")
            self._reset()
            self._settings = {k: v for k, v in vars(cfg).items() if k != "content"}
            self._settings["warmup"] = warmup
            self._stop.clear()
            self._stage = "running"
            self._worker = Thread(target=self._run, args=(cfg, warmup), name="dashboard-runtime")
            self._worker.start()
            return {"state": self._stage}

    def _observe(self, sample):
        with self._lock:
            self._history.append(asdict(sample))
            self._stats.records_processed += 1

    def _emit(self, result: ClassificationResult):
        with self._lock:
            self._events.append(asdict(result))
            self._stats.windows_created += 1
            self._stats.successful_inferences += 1
            self._model["timed_tidl_subgraphs"] = getattr(self._engine, "timed_subgraphs", None)

    def _run(self, cfg, warmup):
        stats = None
        error = None
        try:
            with open_source(cfg, warmup) as source:
                with self._lock:
                    self._source_id = source.source_id
                config = RuntimeConfig(execution_provider=self._model["requested_provider"],
                                       max_records=cfg.count if cfg.content is not None else None)
                stats = run_stream(self._engine, ObservedSource(source, self._observe),
                                   config, self._emit, self._stop)
        except StreamError as exc:
            error = str(exc)[:300]
            stats = exc.stats
        except Exception:
            error = "Kaynak açılamadı veya akış sonlandırılamadı."
        with self._lock:
            if stats is not None:
                self._stats = stats
            elif error:
                self._stats.failed_operations += 1
            self._stage = "error" if error else ("stopped" if self._stop.is_set() else "completed")
            self._error = error

    def _join(self):
        self._stop.set()
        if self._worker:
            self._worker.join()
        return {"state": self._stage}

    def stop(self):
        with self._controls:
            return self._join()

    def close(self):
        with self._controls:
            self._closed = True
            self._join()

    def _status(self):
        times = [e["inference_latency_ms"] for e in self._events]
        summary = _summary(times) if times else {}
        return {
            "state": self._stage, "error": self._error, "mode": self.mode,
            "model": self._model.copy(), "settings": self._settings,
            "source_id": self._source_id, "stats": asdict(self._stats),
            "last_timestamp": self._history[-1]["timestamp"] if self._history else None,
            "performance": {
                "last_ms": times[-1] if times else None, "mean_ms": summary.get("mean"),
                "p95_ms": summary.get("p95"), "sample_count": len(times),
                "end_to_end_ms": self._events[-1]["end_to_end_latency_ms"] if times else None,
            },
        }

    def view(self, name: str) -> dict:
        with self._lock:
            if name == "health":
                return {"status": "error" if self._error else "ok", "state": self._stage,
                        "mode": self.mode, "execution_provider": self._model["execution_provider"]}
            if name == "history":
                return {"history": list(self._history)}
            if name == "events":
                return {"events": list(self._events)}
            if name == "status":
                return self._status()
            latest = {"sample": self._history[-1] if self._history else None,
                      "prediction": self._events[-1] if self._events else None}
            if name == "latest":
                return latest
            if name != "snapshot":
                raise ValueError("Bilinmeyen görünüm.")
            return {"status": self._status(), "latest": latest,
                    "history": list(self._history), "events": list(self._events)}
