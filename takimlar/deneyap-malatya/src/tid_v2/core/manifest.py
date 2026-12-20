"""TİD v2 ham veri seti manifest (`manifest.jsonl`) ve onay durumu yönetimi."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tid_v2.core.features import (
    RawSequence,
    load_raw_npz,
    save_raw_npz,
    sequence_quality_summary,
)

MANIFEST_FILENAME: str = "manifest.jsonl"
VALID_REVIEW_STATUSES: tuple[str, ...] = (
    "approved",
    "pending_approval",
    "rejected",
)


def _normalize_rel_path(rel_path: str | Path) -> str:
    return Path(rel_path).as_posix()


def manifest_path(raw_root: Path | str) -> Path:
    return Path(raw_root) / MANIFEST_FILENAME


def load_manifest(
    raw_root: Path | str, sync_existing: bool = True
) -> list[dict[str, Any]]:
    """manifest.jsonl dosyasını okur; sync_existing=True ise silinmiş dosyaları ayıklar."""
    root = Path(raw_root)
    mpath = manifest_path(root)
    if not mpath.is_file():
        return []

    entries: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    with mpath.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            rel = _normalize_rel_path(item.get("rel_path", ""))
            if not rel:
                continue
            item["rel_path"] = rel
            if sync_existing and not (root / rel).is_file():
                continue
            if rel in seen_paths:
                entries = [e for e in entries if e["rel_path"] != rel]
            seen_paths.add(rel)
            entries.append(item)

    return entries


def save_manifest(raw_root: Path | str, entries: list[dict[str, Any]]) -> None:
    """Tüm manifest girdilerini JSONL formatında yazar."""
    root = Path(raw_root)
    root.mkdir(parents=True, exist_ok=True)
    mpath = manifest_path(root)
    tmp_path = root / f"{MANIFEST_FILENAME}.tmp"
    with tmp_path.open("w", encoding="utf-8") as f:
        for entry in entries:
            normalized = dict(entry)
            normalized["rel_path"] = _normalize_rel_path(normalized["rel_path"])
            f.write(json.dumps(normalized, ensure_ascii=False) + "\n")
    tmp_path.replace(mpath)


def append_manifest_entry(raw_root: Path | str, entry: dict[str, Any]) -> None:
    """Yeni girdi ekler veya aynı rel_path varsa günceller."""
    root = Path(raw_root)
    entries = load_manifest(root, sync_existing=False)
    rel = _normalize_rel_path(entry["rel_path"])
    updated_entry = dict(entry)
    updated_entry["rel_path"] = rel

    replaced = False
    for idx, existing in enumerate(entries):
        if existing.get("rel_path") == rel:
            entries[idx] = updated_entry
            replaced = True
            break
    if not replaced:
        entries.append(updated_entry)

    save_manifest(root, entries)


def update_entry_status(
    raw_root: Path | str, rel_path: str, review_status: str
) -> bool:
    """Kaydın review_status bilgisini hem manifestte hem .npz metadata içinde günceller."""
    if review_status not in VALID_REVIEW_STATUSES:
        raise ValueError(
            f"Geçersiz review_status: {review_status}. Beklenen: {VALID_REVIEW_STATUSES}"
        )

    root = Path(raw_root)
    target_rel = _normalize_rel_path(rel_path)
    entries = load_manifest(root, sync_existing=False)
    found = False
    for entry in entries:
        if entry.get("rel_path") == target_rel:
            entry["review_status"] = review_status
            found = True
            break

    if not found:
        return False

    npz_path = root / target_rel
    if npz_path.is_file():
        raw = load_raw_npz(npz_path)
        raw.meta["review_status"] = review_status
        save_raw_npz(npz_path, raw)

    save_manifest(root, entries)
    return True


def delete_sample(raw_root: Path | str, rel_path: str) -> bool:
    """Örneğe ait .npz dosyasını siler ve manifestten kaldırır."""
    root = Path(raw_root)
    target_rel = _normalize_rel_path(rel_path)
    npz_path = root / target_rel
    existed_file = npz_path.is_file()
    if existed_file:
        npz_path.unlink()

    entries = load_manifest(root, sync_existing=False)
    new_entries = [e for e in entries if e.get("rel_path") != target_rel]
    existed_entry = len(new_entries) != len(entries)
    if existed_entry:
        save_manifest(root, new_entries)

    return existed_file or existed_entry


def next_sample_id(raw_root: Path | str, label: str, prefix: str) -> str:
    """label klasörü altındaki mevcut .npz dosyalarına göre sıradaki sample_id'yi döndürür."""
    class_dir = Path(raw_root) / label
    class_dir.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)\.npz$")
    max_idx = 0
    for fpath in class_dir.glob(f"{prefix}_*.npz"):
        match = pattern.match(fpath.name)
        if match:
            max_idx = max(max_idx, int(match.group(1)))
    return f"{prefix}_{max_idx + 1:04d}"


def save_labeled_sample(
    raw_root: Path | str,
    raw: RawSequence,
    label: str,
    source: str,
    review_status: str,
    signer_id: str,
    session_id: str,
    capture_mode: str,
    prefix: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Kalite özetini hesaplayıp .npz dosyasını kaydeder ve manifest girdisi oluşturur."""
    if review_status not in VALID_REVIEW_STATUSES:
        raise ValueError(
            f"Geçersiz review_status: {review_status}. Beklenen: {VALID_REVIEW_STATUSES}"
        )

    root = Path(raw_root)
    safe_prefix = prefix or f"{source}_{session_id}"
    sample_id = next_sample_id(root, label, safe_prefix)
    rel_path = _normalize_rel_path(Path(label) / f"{sample_id}.npz")
    out_path = root / rel_path

    quality = sequence_quality_summary(raw)
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    seq_to_save = raw.copy()
    merged_meta: dict[str, Any] = dict(seq_to_save.meta)
    if extra_meta:
        merged_meta.update(extra_meta)
    merged_meta.update(
        {
            "sample_id": sample_id,
            "label": label,
            "source": source,
            "review_status": review_status,
            "signer_id": signer_id,
            "session_id": session_id,
            "capture_mode": capture_mode,
            "created_at": created_at,
        }
    )
    seq_to_save.meta = merged_meta
    save_raw_npz(out_path, seq_to_save)

    entry: dict[str, Any] = {
        "sample_id": sample_id,
        "rel_path": rel_path,
        "label": label,
        "source": source,
        "review_status": review_status,
        "signer_id": signer_id,
        "session_id": session_id,
        "capture_mode": capture_mode,
        "created_at": created_at,
        **quality,
    }
    if extra_meta:
        for k in ("idle_type", "source_url", "source_file", "start_sec", "end_sec", "notes"):
            if k in extra_meta:
                entry[k] = extra_meta[k]

    append_manifest_entry(root, entry)
    return entry
