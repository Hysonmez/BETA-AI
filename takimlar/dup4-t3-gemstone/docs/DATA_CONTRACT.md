# Ortak veri sözleşmesi

V1.3 ekip kararı, 13 Aralık 2026. Bu dosya dört çalışma mesajının alanlarını kilitler. Şemalar `schemas/` altındadır. Biçim örnekleri `examples/` altındadır; ölçülmüş montaj değildir ve `source` değeri `representative` olan gözlem resmî skora girmez.

Puanlama etiketi `expected.json` içindedir. Dört çalışma mesajına yazılmaz.

## Birleşim

Micro F1, `decision_point_id` üzerinden birleşir. Bir karar noktasında tek `event_type` vardır. `frame_id` ilgili görüntüdür. `timestamp_ms` oturum başlangıcına göredir. `bbox` pikseldir: sol-üst x, y, genişlik, yükseklik.

## Observation

Gözlem hattı üretir. Montaj durumu taşımaz.

Zorunlu alanlar: `session_id`, `decision_point_id`, `frame_id`, `timestamp_ms`, `source`, `event_type`, `image`, `parts`.

Her parça: `part_id`, `class_id`, `class_name`, `bbox`, `confidence`, `visibility`, `gap_mm`, `evidence_id`. İsteğe bağlı `region_id`.

`part_id` sınıf adı değildir (`washer_1`). Sınıf eşlemesi `configs/class_mapping.json` içindedir: 0 `shaft`, 1 `bearing`, 2 `washer`, 3 `circlip`, 4 `cover`.

Kutu yoksa `bbox` ve `confidence` null olur. `OCCLUDED` veya `UNKNOWN` görünürlükte `gap_mm` null olur. E02 milimetre limiti bu mesajda değildir; montaj reçetesindedir.

Olaylar: `OBSERVE`, `INSTALL`, `REMOVE`, `CHANGE`, `CLOSE`, `RECHECK`. Kapak kutusu `CLOSE` değildir. Olay, operatör bildiriminden veya doğrulanmış durum geçişinden gelir.

## Decision

Karar motoru, C, D ve canlı kayıtta `producer = decision_engine` yazar. A `yolo`, B `yolo_opencv` yazar. Canlı kayıtta `experiment` null'dur.

`error_codes` bu karar noktasındaki hata kümesidir. Boş küme hata yok demektir. F1 bu kümeyi okur. `findings` açıklamadır; kodlarının tekrarsız kümesi `error_codes` ile aynı olmalıdır. Bunu `tests/test_contracts.py` denetler.

`OCCLUDED` veya `UNKNOWN` görünürlükte `assembly_state` yalnız `UNKNOWN` olur. `VISIBLE` iken durum `FULL`, `PARTIAL`, `MISSING` veya `UNKNOWN` olabilir.

`blocked_actions` öğesi `action` ve `part_id` veya `region_id` taşır. İşlemler: `REMOVE`, `ACCESS`, `ADJUST`, `INSTALL`, `CLOSE`, `INSPECT`.

Risk: `VALID`, `FAULTY`, `RISKY`, `UNVERIFIED`.

## Recovery

`status`: `PLAN_FOUND`, `NO_VALID_PLAN`, `NOT_REQUIRED`. Maliyet modeli `UNIFORM_BFS`.

`target_state` planın hedefidir. Anahtar `part_id`. `PLAN_FOUND` değerleri `FULL` ya da henüz takılmayacak parça için `MISSING` olur. `operation_count`, `ordered_actions` uzunluğuna eşittir. `step` 1'den başlar ve kesintisiz gider. İşlem nesnesi Decision ile aynıdır ve `step` taşır.

## Verification

`result`: `SUCCESS`, `FAILED`, `UNVERIFIED`. `new_observation_ids`, yeni gözlemin `frame_id` değerleridir. `SUCCESS` açık hata bırakmaz ve en az bir yeni gözlem ister. `FAILED` en az bir çözülmemiş kod ister.

## Denetim

Takım klasöründen:

```bash
py -3 tests/test_contracts.py
```

JSON Schema alan, enum ve koşullu kısıtları denetler. Python testi hata kümesi eşitliğini, işlem sayısını ve adım sırasını denetler. `jsonschema` çalışma zamanı sözleşmesi ve yerel test için `requirements.txt` içindedir.
