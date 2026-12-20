# Recover entegrasyonu

`src/recovery/recover.py` bir Decision mesajı ile montaj reçetesini alır ve Recovery gövdesini kurar. DAMA, ADG, Verify ve operatör arayüzü bu modülde yoktur.

Giriş `kurtar(recete, karar, ortam="production")` şeklindedir. Temsilî reçete yalnız `ortam="test"` ile kullanılır. Bu sonuç yarışma skoru değildir.

## Sıra

1. Decision, `schemas/decision.schema.json` ile doğrulanır. Hata kodları ile bulgu kodlarının kümesi aynı olmalıdır.
2. Üretim kapısı doğrulanır. Kapı kapalıysa mesaj üretilmez.
3. Bulgular okunur. `E04` ve çözülmemiş `UNKNOWN` başarı veya tamamlanma sayılmaz.
4. Başlangıç durumu Decision parçalarından kurulur. Görünürlük, montaj durumundan ayrı kalır.
5. Hedefler MCRA kurallarıyla belirlenir.
6. Eşit maliyetli BFS çağrılır.
7. Bulunan her adım, reçetedeki geçişle yeniden oynatılır. Koşulsuz `CLOSE`, kanıtsız `INSPECT` ve kanıtsız `ACCESS` kabul edilmez.
8. Recovery gövdesi kurulur. `session_id` ve `decision_point_id` Decision ile aynıdır.
9. Gövde `schemas/recovery.schema.json` ile doğrulanır.

## Mesaj ve entegrasyon ayrımı

Şema durumları `PLAN_FOUND`, `NO_VALID_PLAN` ve `NOT_REQUIRED` olarak kalır. Yeni alan eklenmez.

`RecoverSonucu` şema kaydının yanında durur:

| Çekirdek | `mesaj` | `cozum_yok` | Anlam |
| --- | --- | --- | --- |
| `PLAN_FOUND` | şema kaydı | false | Kanıtlı plan. Montaj doğrulandı demek değildir |
| `NOT_REQUIRED` | boş gövde | false | Açık hata ve belirsizlik yoktur |
| `ulasilamaz` | `NO_VALID_PLAN` | true | Arama bitti, hedefe çıkış yok |
| `e03_kanit_yok` | `NO_VALID_PLAN` | true | Reçete geçişiyle sıra kanıtı kurulamadı |
| `ARAMA_SINIRI` | yok | false | Bütçe doldu. Çözüm yokluğu kanıtı değildir |
| `e04_kanit_yok` | yok | false | Kapatma kanıtı yok. Doğrulama veya tamamlanma iddiası yok |
| `uretim_kapisi`, `karar_gecersiz` | yok | false | Arama yapılmadı |

`montaj_dogrulandi` ve `montaj_tamamlandi` bu modülde hep false kalır. Şema mesajı olmayan sonuçlarda `mesaj` boştur. `cozum_yok` bu boşlukta true olmaz. Doğrulama `docs/VERIFY.md` içindedir.

`E04`, `addressed_error_codes` içine girmez. `NOT_REQUIRED`, açık hata veya `UNKNOWN` varken üretilmez.

## Temsilî sınır

Sökme ve yeniden takma yalnız `tests/fixtures/assembly_recipe_mock.json` içindeki geçişlerden gelir. Segmanı söken bir geçiş yoktur. Bu durumda `E03` için `PLAN_FOUND` üretilmez. Toleranslar null kalır.

## Denetim

Takım klasöründen:

```bash
py -3 tests/test_recover.py
```
