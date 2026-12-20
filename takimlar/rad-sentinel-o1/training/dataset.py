"""Takım dizininde python -m training.dataset build veya check ile çalıştırılır."""

import argparse
import csv
import json
from pathlib import Path

from .integrity import inspect_dataset, verify_dataset
from .sessions import DEFAULT_SEED, SPLITS, STRIDE, WINDOWS_PER_SESSION, sessions, windows
from .storage import REPORT, ROOT, save_index, save_records, save_text, source_path, split_path


def build_dataset(root: Path = ROOT, seed: int = DEFAULT_SEED) -> dict:
    """Her oturumu tek kümeye yazar. Önceki dosyaların üzerine yazmaz."""
    if (root / REPORT).exists():
        saved = json.loads((root / REPORT).read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or saved.get("seed") != seed:
            raise ValueError("Farklı seed için yeni bir çıktı dizini seçin.")
    targets = {split: {} for split in SPLITS}
    for session in sessions(seed):
        originals = tuple(session.simulator().generate(STRIDE * WINDOWS_PER_SESSION))
        save_records(source_path(root, session), originals)
        directory = split_path(root, session.split)
        for name, target, observed in windows(session, originals):
            save_records(directory / "ornekler" / name, observed)
            targets[session.split][name] = target
    for split, labels in targets.items():
        save_index(split_path(root, split), labels)
    report = inspect_dataset(root, seed)
    save_text(root / REPORT, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Sentetik kayıt kalitesi veri kümesi")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Veri kümesini üret ve doğrula.")
    build.add_argument("--seed", type=int, default=DEFAULT_SEED)
    check = commands.add_parser("check", help="Diskteki veriyi değiştirmeden doğrula.")
    for command in (build, check):
        command.add_argument("--root", type=Path, default=ROOT, help="Takım içindeki çıktı kökü.")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(ROOT):
        parser.error("Çıktı kökü takım dizini içinde olmalı.")
    try:
        if args.command == "build":
            report = build_dataset(root, args.seed)
        else:
            report = verify_dataset(root)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    for split, stats in report["splits"].items():
        print(split, len(stats["sessions"]), "oturum,", stats["examples"], "örnek", stats["class_counts"])
    print("Kümeler arası kesişimler", report["overlap"])
    print("Yalnızca sentetik veri doğrulandı.")


if __name__ == "__main__":
    main()
