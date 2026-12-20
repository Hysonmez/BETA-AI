"""Çevresel simülasyon üretme ve tekrar oynatma komutları."""

import argparse
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict
from datetime import timezone
import json
from pathlib import Path
import sys

from .engine import DEFAULT_START, EnvironmentalSensorSimulator, Fault, Sample, parse_timestamp
from .files import open_writer, read_samples, replay_interval
from .stream import paced


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m simulation", description="RAD-SENTINEL O1 sentetik çevre simülatörü"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Özgün ve işlenmiş veri çiftini yaz.")
    generate.add_argument("--seed", required=True, type=int, help="Tekrarlanabilirlik için tam sayı.")
    generate.add_argument("--count", type=int, default=60, help="Özgün örnek sayısı (varsayılan 60).")
    generate.add_argument("--start", default=DEFAULT_START.isoformat(), help="Ofsetli ISO 8601 zaman.")
    generate.add_argument("--output-dir", type=Path, required=True, help="Çıktı dizini.")
    generate.add_argument("--format", choices=("csv", "json", "both"), default="both")
    generate.add_argument("--interval", type=float, default=1.0, help="Örnek aralığı, saniye (1).")
    generate.add_argument(
        "--fault", action="append", default=[], metavar="TÜR:SIRA",
        help="missing, duplicate, wrong_type veya timestamp. Sıra 1'den başlar. Tekrarlanabilir.",
    )
    replay = commands.add_parser("replay", help="Sentetik bir CSV veya JSON dosyasını oynat.")
    replay.add_argument("file", type=Path)
    replay.add_argument("--interval", type=float, help="Oynatma aralığını saniye olarak değiştir.")
    for command in (generate, replay):
        command.add_argument("--realtime", action="store_true", help="Akışı gerçek hızında yayınla.")
    return parser


def _plan(entries: list[str], count: int) -> dict[int, Fault]:
    if count < 1:
        raise ValueError("Örnek sayısı pozitif olmalı.")
    plan = {}
    for entry in entries:
        try:
            name, number = entry.split(":")
            sequence = int(number)
            fault = Fault(name)
        except ValueError as error:
            raise ValueError(f"Hatalı senaryo {entry!r}. Örnek kullanım: --fault missing:3") from error
        if not 1 <= sequence <= count or sequence in plan:
            raise ValueError(f"Her hata için 1 ile {count} arasında ayrı bir sıra seçin.")
        plan[sequence] = fault
    return plan


def _emit(sample: Sample) -> None:
    print(json.dumps(asdict(sample), allow_nan=False), flush=True)


def _generate(args: argparse.Namespace) -> None:
    plan = _plan(args.fault, args.count)
    simulator = EnvironmentalSensorSimulator(args.seed, parse_timestamp(args.start), args.interval)
    folder = args.output_dir
    formats = ("csv", "json") if args.format == "both" else (args.format,)
    manifest = folder / "manifest.json"
    if manifest.exists() or any(folder.glob("original.*")) or any(folder.glob("simulated.*")):
        raise ValueError("Çıktı dizininde önceki bir çalışma var. Yeni bir dizin seçin.")
    folder.mkdir(parents=True, exist_ok=True)
    stream = simulator.generate(args.count)
    if args.realtime:
        stream = paced(stream, args.interval)

    written = 0
    with ExitStack() as stack:
        originals = [stack.enter_context(open_writer(folder / f"original.{fmt}")) for fmt in formats]
        outputs = [stack.enter_context(open_writer(folder / f"simulated.{fmt}")) for fmt in formats]
        for sample in stream:
            for write in originals:
                write(sample)
            for changed in simulator.apply_fault(sample, plan.get(sample.sequence)):
                for write in outputs:
                    write(changed)
                written += 1
                if args.realtime:
                    _emit(changed)

    # Tamamlanmamış bir çalışmaya başarı kaydı yazılmaz.
    metadata = {
        "data_origin": "synthetic",
        "seed": simulator.seed,
        "start": simulator.start.astimezone(timezone.utc).isoformat(),
        "interval_seconds": simulator.interval,
        "original_count": args.count,
        "simulated_count": written,
        "faults": {str(i): fault.value for i, fault in sorted(plan.items())},
    }
    with manifest.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")
    print(f"synthetic | özgün {args.count} | işlenmiş {written} | {folder}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            _generate(args)
        else:
            samples = read_samples(args.file)
            if args.realtime:
                interval = args.interval if args.interval is not None else replay_interval(args.file)
                samples = paced(samples, interval)
            elif args.interval is not None:
                raise ValueError("Oynatma aralığı için --realtime seçeneğini kullanın.")
            for sample in samples:
                _emit(sample)
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))
    return 0
