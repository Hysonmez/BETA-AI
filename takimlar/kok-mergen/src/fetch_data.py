#!/usr/bin/env python3
"""DecoyGuard-Edge Otomatik Ham Veri Toplama Betiği (4 Sınıf).

Kaynak önceliği:
  1. Wikimedia Commons API (açık lisanslı / CC-BY / Public Domain — özellikle test-seti/ için ideal)
  2. DuckDuckGo Görsel Arama (`ddgs` / `duckduckgo_search`) — hedef sayıya ulaşmayan sınıfları tamamlar

Filtreler:
  - Bozuk / okunamayan veya HTML dönen dosyalar elenir.
  - 150x150 pikselden küçük görseller alınmaz.
  - MD5 özetiyle aynı görseller tekilleştirilir.
  - Dosya adları `^[a-z0-9_-]+$` kuralına uygun kaydedilir.
  - Tüm kaynak URL ve lisans bilgileri `data/raw/sources_log.csv` dosyasına yazılır.

Kullanım:
    python3 src/fetch_data.py --out-dir data/raw --target-per-class 120
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

try:
    from ddgs import DDGS  # yeni paket adı
    HAS_DDGS = True
except ImportError:
    try:
        from duckduckgo_search import DDGS  # eski paket adı
        HAS_DDGS = True
    except ImportError:
        HAS_DDGS = False

USER_AGENT = "DecoyGuardEdge-DataFetcher/1.0 (T3-Gemstone-Challenge; educational-research)"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
MIN_SIDE_PX = 150
VALID_STEM_RE = re.compile(r"[^a-z0-9_-]+")

CLASS_QUERIES: dict[str, list[str]] = {
    "real_sam": [
        "S-300 launcher military",
        "Patriot missile battery launcher",
        "Buk-M1 air defense system",
        "military radar truck",
        "S-400 missile launcher",
        "surface-to-air missile launcher vehicle",
    ],
    "decoy_sam": [
        "inflatable S-300 decoy",
        "inflatable missile launcher decoy",
        "inflatable military radar decoy",
        "wooden HIMARS air defense decoy",
        "inflatable military decoy radar",
        "military decoy missile launcher dummy",
    ],
    "real_jet": [
        "fighter jet parked on apron aerial",
        "F-16 on runway tarmac",
        "Su-27 fighter jet tarmac",
        "MiG-29 parked airbase",
        "fighter aircraft parked airbase apron",
        "F-15 fighter jet tarmac",
    ],
    "decoy_jet": [
        "inflatable fighter jet decoy",
        "inflatable Su-27 MiG-31 decoy",
        "painted fighter jet decoy runway satellite",
        "2D painted aircraft decoy tarmac",
        "russian painted decoy aircraft airbase satellite",
        "inflatable military aircraft decoy",
    ],
}


def sanitize_stem(text: str) -> str:
    cleaned = VALID_STEM_RE.sub("_", text.lower()).strip("_")
    return cleaned or "img"


def search_wikimedia(
    session: requests.Session,
    query: str,
    limit: int = 40,
) -> list[dict[str, str]]:
    """Wikimedia Commons API üzerinden görsel URL ve lisans bilgilerini toplar."""
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrlimit": str(min(limit, 50)),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": "1024",
    }
    try:
        resp = session.get(COMMONS_API, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        print(f"  [WM HATA] '{query}': {exc}")
        return []

    pages = data.get("query", {}).get("pages", {})
    results: list[dict[str, str]] = []
    for page in pages.values():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = (info.get("mime") or "").lower()
        if not mime.startswith("image/") or "svg" in mime or "tiff" in mime:
            continue
        w = int(info.get("width") or 0)
        h = int(info.get("height") or 0)
        if w < MIN_SIDE_PX or h < MIN_SIDE_PX:
            continue

        # 1024px thumb varsa onu tercih et (çok hızlı iner), yoksa orijinal URL
        url = info.get("thumburl") or info.get("url")
        if not url:
            continue

        ext = info.get("extmetadata") or {}
        lic_short = (ext.get("LicenseShortName") or {}).get("value", "Wikimedia Commons")
        lic_url = (ext.get("LicenseUrl") or {}).get("value", "")
        lic_str = f"{lic_short} ({lic_url})".strip() if lic_url else str(lic_short)

        results.append(
            {
                "url": url,
                "source": "wikimedia",
                "license": lic_str,
                "query": query,
            }
        )
    return results


def search_ddg(query: str, max_results: int = 45) -> list[dict[str, str]]:
    """DuckDuckGo görsel aramasıyla aday URL'ler toplar."""
    if not HAS_DDGS:
        return []
    results: list[dict[str, str]] = []
    try:
        with DDGS() as ddgs:
            for item in ddgs.images(query, max_results=max_results):
                url = item.get("image") or item.get("thumbnail")
                if not url:
                    continue
                results.append(
                    {
                        "url": url,
                        "source": "ddg",
                        "license": "Web/Source-Review-Required",
                        "query": query,
                    }
                )
    except Exception as exc:
        print(f"  [DDG HATA] '{query}': {exc}")
    return results


def download_and_validate(
    session: requests.Session,
    url: str,
    timeout: int = 15,
) -> tuple[Image.Image, str] | None:
    """Görseli indirir, PIL ile doğrular, >=150x150 kontrolü yapar ve MD5 döndürür."""
    try:
        resp = session.get(url, timeout=timeout, stream=True)
        if resp.status_code != 200:
            return None
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if ctype and "text/html" in ctype:
            return None

        raw = resp.content
        if len(raw) < 4096 or len(raw) > 15 * 1024 * 1024:
            return None

        md5 = hashlib.md5(raw).hexdigest()
        img = Image.open(io.BytesIO(raw))
        img.load()

        if img.width < MIN_SIDE_PX or img.height < MIN_SIDE_PX:
            return None

        # Aşırı ince banner/ikonları ele
        ratio = max(img.width / img.height, img.height / img.width)
        if ratio > 4.5:
            return None

        if img.mode != "RGB":
            img = img.convert("RGB")
        return img, md5
    except Exception:
        return None


def load_existing_state(out_dir: Path, log_path: Path) -> tuple[set[str], set[str], list[dict[str, Any]]]:
    """Önceden indirilmiş görsellerin MD5 ve URL bilgisini yükler (kaldığı yerden devam)."""
    seen_md5: set[str] = set()
    seen_urls: set[str] = set()
    rows: list[dict[str, Any]] = []

    if log_path.is_file():
        with open(log_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                file_path = out_dir / row["class_name"] / row["filename"]
                if file_path.is_file():
                    seen_md5.add(row["md5"])
                    seen_urls.add(row["url"])
                    rows.append(row)
    return seen_md5, seen_urls, rows


def fetch_all(
    out_dir: Path,
    target_per_class: int = 120,
    wm_limit_per_query: int = 40,
    ddg_limit_per_query: int = 45,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "sources_log.csv"
    seen_md5, seen_urls, log_rows = load_existing_state(out_dir, log_path)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    print(f"Hedef: sınıf başına {target_per_class} görsel | DDG aktif: {HAS_DDGS}")

    for cls_name, queries in CLASS_QUERIES.items():
        cls_dir = out_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        existing_count = len(list(cls_dir.glob("*.jpg")))
        print(f"\n=== [{cls_name}] Mevcut: {existing_count} / Hedef: {target_per_class} ===")

        if existing_count >= target_per_class:
            continue

        # 1. Aday URL'leri topla: önce Wikimedia Commons (açık lisanslı), sonra DDG
        candidates: list[dict[str, str]] = []
        for q in queries:
            wm_items = search_wikimedia(session, q, limit=wm_limit_per_query)
            print(f"  [WM]  '{q}' -> {len(wm_items)} aday")
            candidates.extend(wm_items)
            time.sleep(0.35)

        if len(candidates) < target_per_class * 2 and HAS_DDGS:
            for q in queries:
                ddg_items = search_ddg(q, max_results=ddg_limit_per_query)
                print(f"  [DDG] '{q}' -> {len(ddg_items)} aday")
                candidates.extend(ddg_items)
                time.sleep(0.8)

        # 2. Adayları indir, doğrula, tekilleştir ve kaydet
        saved = existing_count
        seq = existing_count
        for cand in candidates:
            if saved >= target_per_class:
                break
            url = cand["url"]
            if url in seen_urls:
                continue
            seen_urls.add(url)

            result = download_and_validate(session, url)
            if result is None:
                continue
            img, md5 = result
            if md5 in seen_md5:
                continue
            seen_md5.add(md5)

            seq += 1
            src_tag = "wm" if cand["source"] == "wikimedia" else "ddg"
            stem = sanitize_stem(f"{cls_name}_{src_tag}_{seq:04d}")
            filename = f"{stem}.jpg"
            save_path = cls_dir / filename
            img.save(save_path, format="JPEG", quality=92)

            log_rows.append(
                {
                    "filename": filename,
                    "class_name": cls_name,
                    "source": cand["source"],
                    "query": cand["query"],
                    "url": url,
                    "license": cand["license"],
                    "width": img.width,
                    "height": img.height,
                    "md5": md5,
                }
            )
            saved += 1
            if saved % 20 == 0 or saved == target_per_class:
                print(f"  -> {cls_name}: {saved}/{target_per_class} kaydedildi")

            # Wikimedia rate-limit nezaketi
            if cand["source"] == "wikimedia":
                time.sleep(0.15)

        print(f"=== [{cls_name}] Tamamlandı: {saved} görsel ===")

    # Kaynak & lisans günlüğünü yaz
    fieldnames = ["filename", "class_name", "source", "query", "url", "license", "width", "height", "md5"]
    with open(log_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"\nToplam loglanan görsel: {len(log_rows)} -> {log_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DecoyGuard-Edge otomatik görsel toplama betiği.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"), help="Ham görsellerin kayıt klasörü")
    parser.add_argument("--target-per-class", type=int, default=120, help="Sınıf başına hedef görsel adedi")
    parser.add_argument("--wm-limit", type=int, default=40, help="Wikimedia sorgu başına limit")
    parser.add_argument("--ddg-limit", type=int, default=45, help="DDG sorgu başına limit")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    fetch_all(
        out_dir=args.out_dir,
        target_per_class=args.target_per_class,
        wm_limit_per_query=args.wm_limit,
        ddg_limit_per_query=args.ddg_limit,
    )
