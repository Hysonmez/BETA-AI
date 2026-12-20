# V1.3 değerlendirme çalıştırıcısı

Bu katman hazırlıktır. `degerlendir.sh` değişmez. Eski kare/daire denemesi `model/` ve `test-seti/` içinde durur. `docs/ARSIV_PLANI.md` yedeği, V1.3 modeli ve sıralı bağımsız oturum hazır olmadan uygulanmaz.

## Jüri arayüzü

Kaynak `README.md`, `olcum/README.md` ve `olcum/calistir.py`.

| Konu | Resmî değer |
| --- | --- |
| Çalışma dizini | Repo kökü. Komut `sudo python3 olcum/calistir.py --takim dup4-t3-gemstone` |
| Betiğin dizini | Takım klasörünün çalışma kopyası. `degerlendir.sh` burada başlar |
| `TAKIM_DIZINI` | Bu kopyanın yolu |
| `TEST_SETI` | Kopyanın `test-seti/` yolu |
| `CIKTI_DIZINI` | `sonuclar/<tarih-saat>/<takım>/cikti` |
| Süre | `degerlendir.sh` için varsayılan 1800 saniye |
| Betik çıkışı 0 | `$CIKTI_DIZINI/sonuc.json` yazıldı ve biçimi geçerli |
| Betik çıkışı 0 değil | `calistirma_hatasi`. Eski `sonuc.json` başarı sayılmaz |
| `sonuc.json` yok veya bozuk | `sonuc_gecersiz` |
| `calistir.py` çıkışı | 0 bütün takımlar başarılı, 1 en az bir takım başarısız, 2 takım bulunamadı, 130 kesinti |

Zorunlu alanlar `metrik_adi` ve `metrik_degeri`. `ornek_sayisi` etiketli karar noktası sayısıdır. `ek_metrikler` sayı eşlemesidir. FPS, P95 ve RAM ölçülmediği için yazılmaz.

## Hazırlık komutu

Takım klasöründen:

```bash
py -3 src/evaluation/calistir_v13.py --test-seti test-seti --cikti <klasör>
```

`degerlendir_v13.sh` aynı ortam değişkenlerini okur. Çıkış 1 güvenli duruştur. Çıkış 2, `TEST_SETI` veya `CIKTI_DIZINI` yoktur. Çıkış 0 bu depoda beklenmez.

## Kapılar

Sıra şöyledir: kare/daire seti, bağımsız manifest, V1.3 ONNX, oturum kimliği ve zaman sırası, doğrulanmış üretim reçetesi, karar motoru, A–B–C–D tahminleri. Biri yoksa `sonuc.durum.json` nedeni yazar ve `sonuc.json` silinir.

`expected.json` yalnız `src/evaluation/` içinde okunur. Karar motoruna giden pakette oturum kimliği ve kare adları vardır. Hata kodu yoktur.

A, B, C ve D aynı karar noktalarında puanlanır. `sonuc.json` içindeki tek sayı, D deneyinin karar noktası Micro F1 değeridir. MCRA ve Verify `rapor.json` içindedir ve F1 alanına eklenmez. Payda sıfırsa gövde yazılmaz.

Bu makinede bağımsız montaj seti, V1.3 ONNX, karar motoru ve doğrulanmış üretim reçetesi yoktur. Eski `agirliklar.json` V1.3 modeli değildir.
