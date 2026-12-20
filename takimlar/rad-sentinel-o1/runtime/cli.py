"""python -m runtime komut satırı."""

import argparse
from collections.abc import Sequence
from dataclasses import asdict, fields, replace
from pathlib import Path
import sys
from threading import Event

from src.application.inference_orchestrator import StreamError
from src.infrastructure.output import write_jsonl, write_prediction, write_report
from src.infrastructure.sources import SyntheticStreamSource

from .config import RuntimeConfig
from .runner import health, load_engine, model_info, replay_source, run_stream


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m runtime", description="Çevrimdışı kayıt bütünlüğü")
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, help="İsteğe bağlı JSON ayar dosyası.")
    common.add_argument("--model", dest="model_path", type=Path)
    common.add_argument("--metadata", dest="metadata_path", type=Path)
    common.add_argument("--preprocessing", dest="preprocessing_path", type=Path)
    common.add_argument("--provider", dest="execution_provider", help="cpu (varsayılan) veya tidl (deneysel)")
    common.add_argument("--artifacts", dest="artifacts_path", type=Path,
                        help="Derlenmiş TIDL dosyalarının dizini.")
    common.add_argument("--window-size", type=int)
    common.add_argument("--format", dest="output_format", choices=("console", "jsonl"))
    common.add_argument("--log-level", type=str.upper, choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    commands.add_parser("info", parents=[common], help="Yerel model sözleşmesini denetle ve göster.")
    commands.add_parser("health", parents=[common], help="Yazılımı sentetik bir pencereyle sınar.")
    simulate = commands.add_parser("simulate", parents=[common], help="Sentetik akıştan tahmin üret.")
    replay = commands.add_parser("replay", parents=[common], help="Simülatör CSV veya JSON dosyası oku.")
    bench = commands.add_parser("benchmark", parents=[common], help="Beklemesiz PC akışını ölç.")
    for command in (simulate, replay, bench):
        command.add_argument("--stride", type=int, help="Pencere adımı, varsayılan 1.")
        command.add_argument("--interval", type=float, help="Örnekler arası saniye.")
        limits = command.add_mutually_exclusive_group()
        limits.add_argument("--count", type=int, dest="max_records", help="En fazla kaç kayıt alınır.")
        if command is not replay:
            command.add_argument("--seed", type=int, default=42)
        if command is not bench:
            command.add_argument("--realtime", action="store_true", help="Örnekler arasında bekle.")
            limits.add_argument("--once", action="store_true", help="İlk tam pencerede dur.")
        if command is simulate:
            limits.add_argument("--continuous", action="store_true", help="Ctrl+C gelene kadar sürdür.")
    replay.add_argument("--input", type=Path, required=True)
    bench.add_argument("--warmup", type=int, default=20, help="Zamanlamaya katılmayan pencere sayısı.")
    return parser


def _config(args: argparse.Namespace) -> RuntimeConfig:
    overrides = {}
    for field in fields(RuntimeConfig):
        value = getattr(args, field.name, None)
        if value is not None:
            overrides[field.name] = value.resolve() if isinstance(value, Path) else value
    config = RuntimeConfig.load(args.config, overrides)
    if getattr(args, "once", False):
        return replace(config, max_records=config.window_size)
    if args.command == "simulate":
        if args.continuous:
            return replace(config, max_records=None)
        if config.max_records is None:
            return replace(config, max_records=60)
    return config


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    stop = Event()
    stage = "configuration"
    try:
        config = _config(args)
        stage = "model_load"
        engine = load_engine(config)
        if config.log_level == "DEBUG":
            write_jsonl({"event": "model_loaded", **model_info(engine)}, sys.stderr)
        stage = args.command
        if args.command == "info":
            report = model_info(engine)
        elif args.command == "health":
            report = health(engine, config)
        elif args.command == "benchmark":
            from .benchmark import benchmark
            report = benchmark(engine, config, args.seed, args.warmup)
        else:
            stage = "source"
            if args.command == "simulate":
                source = SyntheticStreamSource(args.seed, config.interval or 1.0, args.realtime)
            else:
                source = replay_source(args.input, config, args.realtime)
            stage = "output"
            stats = run_stream(
                engine, source, config,
                lambda result: write_prediction(result, config.output_format, sys.stdout), stop,
            )
            if not stats.windows_created and args.once:
                raise StreamError("source", "Tek çıkarım için yeterli kayıt alınamadı.")
            if config.log_level in ("INFO", "DEBUG") or (
                not stats.windows_created and config.log_level == "WARNING"
            ):
                write_jsonl({"event": "stream_end", **asdict(stats)}, sys.stderr)
            return 0
        stage = "output"
        write_report(report, config.output_format, sys.stdout)
        return 0
    except KeyboardInterrupt:
        write_jsonl({"status": "stopped", "stage": args.command}, sys.stderr)
        return 130
    except Exception as error:
        # ONNX Runtime'ın yerel istisnaları da stdout akışından ayrı tutulur.
        failure = {
            "status": "error", "stage": error.stage if isinstance(error, StreamError) else stage,
            "message": str(error) or type(error).__name__,
        }
        if isinstance(error, StreamError) and error.stats is not None:
            failure["stats"] = asdict(error.stats)
        write_jsonl(failure, sys.stderr)
        return 1
    finally:
        stop.set()
