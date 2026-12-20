# Verify

Yeni gözlem ve yeni karar, Recovery planının uygulandığını kendiliğinden göstermez. `PLAN_FOUND` uygulanmış düzeltme değildir. Sonuç Micro F1 hesabına girmez.

Giriş `dogrula_plani(recete, plan, gozlemler, karar)`. Şema `schemas/verification.schema.json` değişmez. Sonuçlar `SUCCESS`, `FAILED` ve `UNVERIFIED` olarak kalır.

## Kanıt ve başarısızlık

Şema, kanıt yetersizliğini ayrı bir durum olarak taşımaz. `UNVERIFIED` bu yetersizlik için kullanılır. `FAILED` yalnız yeni karardaki hata kodu, görünen parçayla ve kodun istediği kanıtla birlikte varsa yazılır.

| Durum | Şema | Çalışma katmanı |
| --- | --- | --- |
| Hedef tuttu, açık hata yok, kanıt tam | `SUCCESS` | `gercek_basari` yalnız doğrulanmış üretim reçetesi ve `camera` kaynağında true olabilir |
| Yeni kararda görünen hata sürüyor veya yeni hata var | `FAILED` | `hata_suruyor` veya `yeni_hata` |
| Ölçü, doğrulanmış tolerans, sıra, kapatma, zaman, görünürlük veya oturum kanıtı yok | `UNVERIFIED` | `kanit_yetersiz`. `unresolved_errors` boş kalır |
| Doğrulanmış `gap_mm` karşılaştırıcısı ihlal edildi | `FAILED` | `tolerans_ihlali`. `hata_suruyor` |

Temsilî reçeteyle üretilen `SUCCESS`, `gercek_basari` false taşır. Yarışma skoru değildir.

## Denetimler

- Oturum, plan ve yeni karar arasında aynıdır.
- Yeni karar noktası, planın noktasından farklı olmalıdır. Bu fark tek başına yetmez. Planın karar noktasındaki bir gözlemin `timestamp_ms` değeri, yeni gözlemlerden ve yeni karardan küçük olmalıdır. Bu kanıt yoksa veya zaman geriye gidiyorsa sonuç `UNVERIFIED` olur.
- Hedef durumlar yeni kararın montaj durumlarıyla karşılaştırılır. `UNKNOWN` ve örtülü parça doğrulanmış sayılmaz.
- `E02`, reçetedeki `gap_mm` kaydıyla değerlendirilir. Karşılaştırma yalnız `verification.status = VERIFIED`, `tolerances_measured = true`, kayıt durumu `MEASURED`, sayısal `tolerance_mm` ve `lte`, `gte` veya `eq` birlikte varken yapılır. `eq` ek bir tolerans bandı kullanmaz. Sayısal ölçümün varlığı başarı değildir. Doğrulanmış tolerans yoksa sonuç `UNVERIFIED` olur. Doğrulanmış karşılaştırıcı ihlal edilirse sonuç `FAILED` ve `unresolved_errors` içinde `E02` olur.
- `E03` için planın `REMOVE` ve `INSTALL` eylemleri, yeni gözlemlerde aynı parçada ve artan zamanda görünmelidir. Yeniden takılan parçanın reçete bağımlılığı, bu `INSTALL` zamanından önce kurulmuş olmalıdır. Bağımlılık kanıtı yoksa sonuç `UNVERIFIED` olur.
- `E04` için reçetedeki kapatma ön koşulları ve yeni `CLOSE` gözlemi gerekir. Koşullar görünen durumla tutmuyorsa ve yeni kararda `E04` varsa sonuç `FAILED` olur. Üretim reçetesinde bu koşul listesi boştur.
- Açık hata kodu veya çözülmemiş kanıt eksikliği varken `SUCCESS` üretilmez.
- Recovery mesajı yoksa şema kaydı üretilmez.
- Doğrulanmamış üretim reçetesi gerçek montaj başarısı üretmez.

`decision_point_id` doğrulama mesajında planın karar noktasıdır. `new_observation_ids` yeni gözlemlerin `frame_id` değerleridir.

## Denetim

Takım klasöründen:

```bash
py -3 tests/test_verify.py
py -3 tests/test_recovery_pipeline.py
```
