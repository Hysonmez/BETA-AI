# Mekanik montaj reçetesi

V1.3 redüktör alt montajı. Bu dosya reçetenin alanlarını ve doğrulama kapısını tanımlar. MCRA araması `src/recovery/mcra.py` içindedir. DAMA ve ADG bu dosyada yazılmaz.

Parça sınıfları `configs/class_mapping.json` ile kilitlidir: 0 `shaft`, 1 `bearing`, 2 `washer`, 3 `circlip`, 4 `cover`. Sınıf kimlikleri değiştirilmez.

## İki reçete

| Dosya | Rol | Kullanım |
| --- | --- | --- |
| `configs/assembly_recipe.json` | `production` | Üretim adayı. Sıra, bağımlılık, erişim, işlem ve kapatma listeleri boştur. Doğrulama `UNVERIFIED`. |
| `tests/fixtures/assembly_recipe_mock.json` | `representative` | Yalnız yazılım testi. Temsilî bir sıra taşır. Fiziksel doğrulama ve yarışma skoru değildir. |

İkisi de `production_plan_allowed: false` taşır. Ölçülmemiş `tolerance_mm` değeri null'dur. Şema `schemas/assembly_recipe.schema.json` içindedir.

Parça ve bölge kimlikleri, dondurulmuş sözleşme örnekleriyle aynıdır: `shaft_1` / `shaft_seat`, `bearing_1` / `bearing_seat`, `washer_1` / `washer_seat`, `circlip_1` / `circlip_seat`, `cover_1` / `cover_seat`. Bu kimlikler koordinat ölçümü değildir.

## Alanlar

- `verification`: `UNVERIFIED` veya `VERIFIED`. Altı bayrak sıra, bağımlılık, erişim, sökme-takma, tolerans ve kapatma içindir. Temsilî reçete `VERIFIED` olamaz.
- `production_plan_allowed`: true yalnız `role = production` ve `verification.status = VERIFIED` iken şemadan geçer.
- `parts`: `part_id`, sınıf çifti, `region_id`, `valid_target_states`. Plan hedefi `FULL` veya `MISSING` olabilir. `PARTIAL` ve `UNKNOWN` hedef değildir.
- `regions`: bölge kimliği ve bağlı parça kimlikleri.
- `dependencies`: `part_id`, `depends_on`, `status`. Durum `REPRESENTATIVE` veya `VERIFIED` olur. Doğrulanmamış üretim reçetesinde dizi boştur. Bilinmeyen kenar, kural diye yazılmaz.
- `sequence`: `status` ve `part_ids`. Üretimde `UNVERIFIED` ve boş dizi. Temsilî reçetede `REPRESENTATIVE`.
- `access_constraints`: bir bölgeyi kapatan `blocked_by_part_id`.
- `operations`: işlem sözlüğü `REMOVE`, `ACCESS`, `ADJUST`, `INSTALL`, `CLOSE`, `INSPECT`. Her kayıt `preconditions` ve `transition` taşır. `transition` null olabilir. İşlem, `part_id` veya `region_id` ister.
- `geometry_requirements`: E02 için `measure = gap_mm`. `UNMEASURED` iken tolerans ve karşılaştırıcı null'dur. `MEASURED` sayısal tolerans ve `lte`, `gte` veya `eq` ister. Negatif tolerans geçersizdir.
- `close_preconditions`: yalnız `CLOSE`. Gerekli parça durumlarını taşır.

Doğrulanmış bir reçetede sıra, bağımlılık, erişim, işlem ve kapatma kayıtlarının durumu `VERIFIED` olmak zorundadır. Bu koşul şemadadır. Kayıtlı iki dosya bu duruma geçmez.

## Üretim kapısı

`tests/test_assembly_recipe.py` içindeki `uretimde_kullanilabilir` arama yapmaz. Şu hallerde false döner:

- rol temsilîdir
- doğrulama `VERIFIED` değildir
- `production_plan_allowed` false'tur
- bir doğrulama bayrağı false'tur
- bir `tolerance_mm` null'dur
- sıra, bağımlılık, erişim, işlem veya kapatma kaydı yok ya da `VERIFIED` değildir
- parça, bölge veya döngü denetimi hata verir

Recover, üretim reçetesiyle plan kurmadan önce bu kapıyı uygular. Kapı kapalıyken geçerli sonuç `PLAN_FOUND` değildir. Maliyet modeli reçetede değildir. Recovery mesajındaki model `UNIFORM_BFS` olarak kalır.

Test, kapının açık dalını yalnız bellek içinde dener. Bu deneme diske yazılmaz ve ölçülmüş milimetre limiti değildir.

## Entegrasyon

| Parça | Reçeteden okuyacağı yer | Bu aşamada |
| --- | --- | --- |
| DAMA | `parts` kimliği, sınıf, bölge ve izinli hedef durumlar | Çalışma durumu reçetede tutulmaz |
| ADG | `dependencies` ve `sequence` | Üretim grafiği boştur. E03 bu dosyadan üretilemez |
| Predict / Detect | `geometry_requirements` | E02 limiti yoktur. `gap_mm` karşılaştırması bekler |
| MCRA / Recover | `operations` ön koşulu ve durum geçişi, erişim, kapı | Arama `src/recovery/` altındadır. Üretim planı kapalı |
| Verify | `close_preconditions`, `geometry_requirements`, `dependencies` | Ayrıntı `docs/VERIFY.md`. Doğrulanmamış toleransla E02 başarısı yazılmaz |

Gözlem, karar, düzeltme ve doğrulama mesajlarının şemaları değişmez. `expected.json` reçeteye yazılmaz.

## Fiziksel doğrulama bekleyenler

- Montaj sırası
- Parçalar arası bağımlılık
- Fiziksel erişim kısıtı
- Sökme ve takma ön koşulları ile durum geçişleri
- `gap_mm` limiti ve karşılaştırıcı
- Kapatma ön koşulları
- Doğrulama bayraklarının gerçek ölçümle true olması

Bunlar dolmadan `configs/assembly_recipe.json` doğrulanmış sayılmaz.

## Denetim

Takım klasöründen:

```bash
py -3 tests/test_assembly_recipe.py
py -3 tests/test_contracts.py
```

Bu denetim jüri ölçümü değildir. `degerlendir.sh` ve `olcum/` bu reçeteye bağlanmaz.
