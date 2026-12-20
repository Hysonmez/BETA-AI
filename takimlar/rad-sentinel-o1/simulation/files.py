"""Sentetik çevre kayıtları için UTF-8 CSV ve JSON dosyaları."""

from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
import csv
from dataclasses import asdict, fields
import json
from pathlib import Path
from typing import TextIO

from .engine import Sample


_COLUMNS = tuple(field.name for field in fields(Sample))
_JSON_RECORD_LIMIT = 1_048_576  # Tamamlanmayan nesnelerin de bellekte büyümesini önler.


def _format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in (".csv", ".json"):
        raise ValueError("Simülasyon dosyasının uzantısı .csv veya .json olmalı.")
    return suffix


@contextmanager
def open_writer(path: Path) -> Iterator[Callable[[Sample], None]]:
    """Yeni bir dosyaya sırayla yazar. Mevcut dosyaların üzerine yazmaz."""
    suffix = _format(path)
    with path.open("x", encoding="utf-8", newline="") as stream:
        if suffix == ".csv":
            writer = csv.DictWriter(stream, fieldnames=_COLUMNS, lineterminator="\n")
            writer.writeheader()
        else:
            stream.write("[")
        separator = "\n"

        def write(sample: Sample) -> None:
            nonlocal separator
            if not isinstance(sample, Sample):
                raise TypeError("Yalnızca sentetik Sample kayıtları yazılabilir.")
            if suffix == ".csv":
                writer.writerow(asdict(sample))
            else:
                row = json.dumps(asdict(sample), ensure_ascii=False, allow_nan=False)
                stream.write(separator + row)
                separator = ",\n"

        try:
            yield write
        finally:
            if suffix == ".json":
                stream.write("\n]\n")


def _csv_rows(stream: TextIO) -> Iterator[dict]:
    # DictReader boş satırları atlar. Her fiziksel kayıt hatası görünür kalmalı.
    reader = csv.reader(stream, strict=True)
    header = next(reader, [])
    if len(header) != len(_COLUMNS) or set(header) != set(_COLUMNS):
        raise ValueError("CSV başlığı simülatör alanlarıyla eşleşmiyor.")
    for values in reader:
        if len(values) != len(header):
            raise ValueError(f"CSV satırı {reader.line_num} eksik veya fazla alan içeriyor.")
        row = dict(zip(header, values, strict=True))
        try:
            row["sequence"] = int(row["sequence"])
            for name in ("humidity_pct", "pressure_hpa", "temperature_c"):
                if name == "temperature_c" and row[name] == "invalid":
                    continue
                row[name] = float(row[name])
        except ValueError as error:
            raise ValueError(f"CSV satırı {reader.line_num} sayısal değer bekliyor.") from error
        yield row


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("JSON kaydı yinelenen alan adı içeriyor.")
    return row


def replay_interval(path: Path) -> float:
    """Simülatörün çalışma kaydı yoksa bir saniyelik örnek aralığını kullanır."""
    manifest = path.with_name("manifest.json")
    if path.stem not in ("original", "simulated") or not manifest.is_file():
        return 1.0
    metadata = json.loads(manifest.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    if not isinstance(metadata, dict) or metadata.get("data_origin") != "synthetic":
        raise ValueError("Çalışma kaydı synthetic etiketi içermeli.")
    interval = metadata.get("interval_seconds")
    if type(interval) not in (int, float):
        raise ValueError("Çalışma kaydında sayısal interval_seconds alanı gerekli.")
    return interval


def _json_rows(stream: TextIO) -> Iterator[dict]:
    """JSON dizisini nesne nesne çözer. Satır sonları kayıt sınırı değildir."""
    decoder = json.JSONDecoder(object_pairs_hook=_unique_fields)
    chunks = iter(lambda: stream.read(8192), "")
    buffer = ""

    def peek() -> str:
        nonlocal buffer
        buffer = buffer.lstrip(" \t\r\n")
        while not buffer:
            chunk = next(chunks, "")
            if not chunk:
                return ""
            buffer = chunk.lstrip(" \t\r\n")
        return buffer[0]

    if peek() != "[":
        raise ValueError("JSON kökünde bir kayıt dizisi bekleniyor.")
    buffer = buffer[1:]
    if peek() != "]":
        while True:
            if peek() != "{":
                raise ValueError("JSON dizisinde kayıt nesnesi bekleniyor.")
            while True:
                try:
                    row, end = decoder.raw_decode(buffer)
                    break
                except json.JSONDecodeError:
                    if len(buffer) >= _JSON_RECORD_LIMIT:
                        raise ValueError("JSON kaydı çok büyük veya bozuk.") from None
                    chunk = next(chunks, "")
                    if not chunk:
                        raise
                    buffer += chunk
            if end > _JSON_RECORD_LIMIT:
                raise ValueError("JSON kaydı çok büyük.")
            buffer = buffer[end:]
            separator = peek()
            if separator not in (",", "]"):
                raise ValueError("JSON kaydından sonra virgül veya dizi sonu bekleniyor.")
            yield row
            if separator == "]":
                break
            buffer = buffer[1:]
    buffer = buffer[1:]
    if peek():
        raise ValueError("JSON dizisinden sonra ek içerik var.")


def read_samples(path: Path) -> Generator[Sample, None, None]:
    """Kayıtları dosya sırasıyla okur. Eksik kaynak etiketini tamamlamaz."""
    suffix = _format(path)
    with path.open(encoding="utf-8", newline="") as stream:
        try:
            rows = _csv_rows(stream) if suffix == ".csv" else _json_rows(stream)
            for number, row in enumerate(rows, start=1):
                if not isinstance(row, dict) or row.keys() != set(_COLUMNS):
                    raise ValueError(f"{number}. kaydın alanları simülatörle eşleşmiyor.")
                try:
                    yield Sample(**row)
                except ValueError as error:
                    raise ValueError(f"{number}. kayıt geçersiz. {error}") from error
        except (csv.Error, ValueError, OverflowError, RecursionError) as error:
            raise ValueError(f"{path.name} okunamadı. {error}") from error
