"""python -B -m tests.jury_fixture yalnızca geçici ve bağımsız örnekleri değerlendirir."""

import json
import os
from pathlib import Path
from random import Random
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

from simulation.engine import EnvironmentalSensorSimulator, Fault
from simulation.files import open_writer
from src.application.features import WINDOW_SIZE
from .test_scaffold import BASH


ROOT = Path(__file__).resolve().parents[1]
SEED = 91234000
SCENARIOS = {
    "valid_record": None,
    "missing_record": Fault.MISSING,
    "duplicate_record": Fault.DUPLICATE,
    "invalid_format": Fault.WRONG_TYPE,
    "timestamp_inconsistent": Fault.TIMESTAMP,
}


def make_fixture(directory: Path, seed: int = SEED, repeats: int = 5) -> None:
    """Her CSV ayrı seed ile başlar. Eğitim veya jüri dosyaları okunmaz."""
    labels = json.loads((ROOT / "model/metadata.json").read_text(encoding="utf-8"))["class_labels"]
    samples = directory / "ornekler"
    samples.mkdir(parents=True)
    (directory / "siniflar.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    index = ["dosya_adi,sinif_no"]
    cases = list(SCENARIOS) * repeats
    rng = Random(seed)
    rng.shuffle(cases)
    for i, label in enumerate(cases):
        simulator = EnvironmentalSensorSimulator(seed=seed + i)
        rows = tuple(simulator.generate(WINDOW_SIZE + 1))
        pos = rng.randrange(1, WINDOW_SIZE - 1)
        changed = simulator.apply_fault(rows[pos], SCENARIOS[label])
        observed = rows[:pos] + changed + rows[pos + 1:]
        name = f"ornek_{80000 + i:05d}.csv"
        with open_writer(samples / name) as write:
            for row in observed[:WINDOW_SIZE]:
                write(row)
        index.append(f"{name},{labels.index(label)}")
    (directory / "etiketler.csv").write_text("\n".join(index) + "\n", encoding="utf-8")


def run_script(team: Path, dataset: Path, output: Path, cwd: Path, **extra: str):
    env = dict(os.environ, TAKIM_DIZINI=str(team), TEST_SETI=str(dataset), CIKTI_DIZINI=str(output))
    if sys.prefix != sys.base_prefix:
        env["VIRTUAL_ENV"] = sys.prefix
    else:
        env.pop("VIRTUAL_ENV", None)
    env.update(extra)
    return subprocess.run(
        [BASH, (team / "degerlendir.sh").as_posix()], cwd=cwd, env=env,
        capture_output=True, encoding="utf-8", errors="replace", timeout=90,
    )


def official_result(path: Path) -> dict:
    """Yalnızca değişmemiş dosya doğrulayıcısını çağırır. Kart çalıştırıcısını başlatmaz."""
    reference = ROOT.parents[1] / "olcum" / "calistir.py"
    validate = runpy.run_path(str(reference))["sonucu_dogrula"]
    return validate(path)


def main() -> None:
    with TemporaryDirectory(prefix="offline fixture ", dir=ROOT / "tests") as folder:
        base = Path(folder)
        dataset, output = base / "synthetic windows", base / "run output"
        make_fixture(dataset)
        completed = run_script(ROOT, dataset, output, base)
        if completed.returncode:
            raise SystemExit(completed.stderr)
        result = official_result(output / "sonuc.json")
        details = json.loads((output / "evaluation_details.json").read_text(encoding="utf-8"))
        print(json.dumps({
            "scope": "temporary_synthetic_fixture", "seed": SEED,
            "sonuc.json": result, "evaluation_details.json": details,
        }, allow_nan=False, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
