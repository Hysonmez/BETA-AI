# Sistem mimarisi

Döngü Predict, Detect, Recover ve Verify'dır. Ayrıntılı önceki metin `docs/PROJECT_ARCHITECTURE.md` içindedir.

## Katmanlar

| Katman | Yer | Görev |
| --- | --- | --- |
| Görüntü | `src/vision` | V21 ONNX, güven 0,50, yuva kanıtı |
| Uyarlama | `src/vision/adapter.py` | Gözlem sözleşmesi |
| Karar | `src/decision` | İki tutarlı görünür kayıt. E01–E04 |
| Kurtarma | `src/recovery` | MCRA. Erişim belirsizse plan kurulmaz |
| Doğrulama | `src/recovery/verify.py` | Plandan sonraki kare |
| Arayüz | `ui`, `src/ui_server.py` | Yalnız `127.0.0.1` |

## Karar sınırı

Tek kare montaj durumu değildir. Aynı parçanın son iki bağımsız görünür kaydı aynı sonucu vermelidir. UNKNOWN eksik sayılmaz. Deneysel beş gözlem kuralı ürüne alınmadı.

## Gözlem talebi

`src/vision/gozlem_talebi.py` kanıt yetmediğinde ayrı talep üretir. Talep hata kodu ve plan taşımaz. Arayüz şu mesajları gösterir:

- Görüntü yetersiz
- Aşırı ışık yansıması
- Montaj bölgesi örtülü
- Kamera açısını değiştiriniz
- Parçayı yeniden gösteriniz

Aynı mesaj sürdükçe yeni uyarı gibi tekrarlanmaz.

## Ayrı tutulan çalışma

`gelistirme/v24` OpenCV segman denemesidir. `src/vision/modul.py` bu yöntemi çağırmaz. V21 aktif modeldir.

## Eğitim ve kart

Eğitim kişisel bilgisayar, GPU veya bulutta yapılabilir. Kart çıkarımı yalnız O1 üzerindedir. Ayrıntı `docs/EGITIM_VE_KART.md` ve `O1_TEST_RAPORU.md` içindedir.
