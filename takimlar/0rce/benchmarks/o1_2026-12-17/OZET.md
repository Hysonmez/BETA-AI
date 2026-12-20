# O1 kart oturumu (2026-12-17)

Gerçek T3 Gemstone O1, uzaktan erişim; kart masada hareketsiz. Repo `main` (52240e5): ICM-20948 FIFO hız arızası
düzeltmesi dahil. Kurulum `scripts/remote_session.sh --setup` ile yeniden başlatmasız `HAZIR` oldu
(`bekleyen/kurulum_konsol.txt`). Bu klasör ham sonuçları içerir; belgelere ayrıntılı işleme sonra yapılacaktır.

| Adım | Sonuç | Klasör |
|---|---|---|
| Resmî jüri betiği (`olcum/calistir.py`, TIDL) | **basarili**, macro F1 0,949904 | `resmi_calistir/` |
| Sonuç karşılaştırıcı (ADR-0032) | **AYNI** (çıkış 0): 480/480 aynı tahmin, model SHA'ları eşleşiyor | `resmi_calistir/karsilastirma.txt` |
| ADR-0031 yük altında gerçek zamanlılık (yeniden koşu) | **GEÇTİ**: 8/8 hücre geçerli; tidl ve cpu R1–R4 geçti; FIFO sıfırlama / okuma hatası / kayıp 0 | `rt_yuk/` |
| ADR-0029 sensör arızası kapısı | **KALDI** (aşağıya bakın) | `sensor_ariza/` |
| ADR-0030 dinlenme tutarlılığı (bilgi, karara girmez) | 480 s, 0 bayrak; yerçekimi normu 1,016 g, eğim 0,03° | `tutarlilik/` |
| Yanlış alarm ölçümü (öğren-izle, bu oturumda eklendi) | 45,9 dk'da **0 anomali olayı** | `yanlis_alarm/` |
| ADR-0027 sensör zinciri v2 | atlandı (tek deneme kuralı; 2026-12-16'da kaldı) | — |

## ADR-0031 (yük altında gerçek zamanlılık)

Önceki koşunun (2026-12-16) EKSİK kararına yol açan geçersiz hücre bu kez oluşmadı; 8 hücrenin hepsi geçerli.
Yükte pencere süresi p99: tidl varsayılan 16,78 ms → çekirdek sabitleme + RT ile 11,66 ms; cpu 14,64 → 11,14 ms
(sınır 42,67 ms; son tarih kaçırma 0). Ayrıntı: `rt_yuk/OZET.md`. Bu koşu ADR-0031'in ön kayıtlı kurallarıyla
aynen değerlendirildi; 2026-12-16 kararı (EKSİK) değiştirilmez, bu yeni bir koşudur.

## ADR-0029 (sensör arızası kapısı): KALDI

- K1, K2, K4 geçti: yazılımda enjekte edilen (SİMÜLASYON) dört arızanın (donma, veri kaybı, doyma, jiroskop
  kayması) dördü de zamanında `SENSOR_INVALID` / bayrakla yakalandı ve her birinden sonra 1 pencerede normale dönüldü.
- K3 (dinlenmede yanlış sensör alarmı yok) kaldı: arızalardan önceki 120 s'de 141 geçersiz pencere / 36
  `SENSOR_INVALID` olayı, sonraki 120 s'de 27 / 7. Geçersiz pencerelerin nedeni `timestamp_gap`; koşu boyunca
  sürücü 4.751 örnek kaybı, 4.518 geç ve 10.859 yinelenen örnek saydı, FIFO sıfırlama 0. Bu, betiğin kullandığı
  okuma kipinin (FIFO değil) örnek kaçırmasıyla uyumlu bir ön değerlendirmedir; kesin neden incelenecektir.
  Ön kayıtlı kural gevşetilmez, karar KALDI'dır.

## Yanlış alarm ölçümü (öğren-izle, ADR-0009 katmanı)

- 60 s öğrenme (`--ignore-idle-gate` ile: kart tamamen hareketsiz olduğundan boşta kapısının altında kaldı; ilk
  deneme bu yüzden taban üretmedi, `learn.txt` ikinci denemedir), ardından 2.754 s (45,9 dk) `live --baseline`.
- 31.640 pencere; anomali olayı (SUSPECTED_ANOMALY / DEVICE_ANOMALY) **0**, yeni bölüm (novel_episodes) 0,
  sağlık indeksi 100. Gözlenen yanlış anomali alarmı 0/45,9 dk; 0 olay için %95 üst sınır ≈ 3,9 / saat.
- 318 `SENSOR_INVALID` olayı ve 1.269 geçersiz pencere (%4,0) oluştu; nedeni yine örnek kaybı / zaman damgası
  boşluğu (sürücü: kayıp 20.246, geç 20.019, yinelenen 66.431, FIFO sıfırlama 0, hız arızası 0). Bunlar sensör
  geçerlilik bayraklarıdır, anomali alarmı değildir; ancak sahada kullanıcıya görünür ve ayrıca raporlanmalıdır.
- Çıkarım p99 2,35 ms (TIDL), uçtan uca p99 23,8 ms, en yüksek RSS 60,8 MB.
- Sınır: hareketsiz bir kart en kolay durumdur; titreşen gerçek bir makinedeki yanlış alarm oranını göstermez.

Gizlilik (2026-12-18): önceki arşivlerle aynı kurala uyması için `resmi_calistir/ozet.json` içindeki
`ortam.makine` alanı (kartın ana makine adı) `<kaldirildi>` yapıldı. Başka değişiklik yapılmadı; ölçüm değerleri,
skorlar ve öteki alanlar olduğu gibidir.
