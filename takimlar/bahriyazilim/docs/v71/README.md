# Bahrirota AQUA V7.1 · Deney sonuçları

19 Aralık 2026 · Yerel aday · Mac arm64, Python 3.11.16, NumPy 1.26.4, ONNX Runtime 1.21.0, CPU

**Kapsam.** Tüm yeniden oynatmalar geliştirme verisi kullanır. A3K tek dolumdur. O1-11 ve oda verileri daha önce incelendi. V7.1 için yeni kart, canlı sensör veya TIDL8 ölçümü yok. Önceki O1 deneyi, yeni panelin ve algoritmanın hızını kanıtlamaz. 3D gövde bir deney ekranıdır. Sistem fiziksel komut göndermez.

## Isınma olayları

Beşli sıcaklık medyanı, 10 saniye önceki medyana göre en az 0,08 °C arttığında bir olay sayıyoruz. Ardışık olaylar arasında 30 saniyeden fazla süre arıyoruz. Ön uyarı, sonraki 1–30 saniyede gerçekleşen en çok bir olayla eşleşir. Bu, sıcaklık artışının erken işaretidir. Yangın veya arıza etiketi değildir.

| Veri | Olay | V7 eşleşen | V7.1 eşleşen | V7.1 uyarı payı (sn) |
|---|---:|---:|---:|---|
| Eğitim | 2 | 1 | 2 | 1, 2 |
| Doğrulama | 1 | 1 | 1 | 2 |
| Kalibrasyon | 3 | 2 | 3 | 2, 2, 23 |
| Oda arşivi | 4 | 4 | 4 | 2, 22, 22, 24 |
| O1-11 kaydı | 1 | 0 | 1 | 2 |

[Olay kayıtlarında](isinma.json) tamamlanan pencerelerde yanlış uyarı 2’den 0’a, kaçan olay 3’ten 0’a indi. İki sürümde de oda kaydının 578. saniyesindeki uyarı sonuçlanmadı. Yedi olayda yalnız 1–2 saniye kazanıldı. Oda kaydındaki ilk olayda V7'nin 29 saniyelik payı 2 saniyeye düştü. 300 saniyelik sakin seyir simülasyonunda V7’nin beş yanlış ve bir sonuçlanmamış uyarısı vardı. V7.1 uyarı üretmedi. Isınma simülasyonunda 7. saniyedeki uyarı 14. saniyedeki olayı yakaladı.

V7.1 son beş ölçümün medyan artışlarını biriktirir. Her saniye 0,002 °C düşer ve toplam 0,04 °C’ye ulaştığında uyarır. Bekleme süresinde aynı artışı yeniden biriktirmez. Çevrim uyarısı yalnız mevcut oturumda bir önceki çevrim tahmini gerçekleşince etkinleşir. Sonraki tahmin karşılıksız kalırsa bu izin kalkar. Eşik uyarısı ve sanal fan ayrı çalışır.

## 30 saniye sonrası için ortalama mutlak hata

| Kayıt ve hedef sayısı | Kanal | Son ölçüm | V7 | V7.1 uyarlamalı |
|---|---|---:|---:|---:|
| O1-11 · 81 | Sıcaklık (°C) | 0,0448 | 0,0486 | 0,0396 |
| O1-11 · 81 | Bağıl nem (yüzde puan) | 0,3991 | 0,4550 | 0,4552 |
| Oda · 561 | Sıcaklık (°C) | 0,0595 | 0,0391 | 0,0447 |
| Oda · 561 | Bağıl nem (yüzde puan) | 0,0512 | 0,0498 | 0,0439 |

[Kaynak sonuçlar](ortam.json). Çevrim bir odadan öğrenildi. Panel her kanal için V7, çevrim etkisi kaldırılmış tahmin ve beşli medyanı karşılaştırır. İlk 10 hedef sonuçlanana kadar çevrimsiz aday kullanılır. Ardından son 30 sonuçlanmış hatanın ortalaması en düşük olan seçilir. Aynı ağ çıktısı iki adayda paylaşılır. Son ölçüm ayrı bir karşılaştırmadır. O1-11 sıcaklık hatası V7’ye göre %18,5 düştü, oda sıcaklık hatası %14,3 arttı. O1-11 neminde son ölçümü korumak hâlâ daha iyi. Tahminler fana veya pompaya komut vermez.

[V7 ufuk modellerinin katkısı](ag.json) için hatayı son ölçümün hatasına böldük. 1’in altı daha iyi. O1-11’de sıcaklık ve nem oranları 1,084 ve 1,140, ufuk modelleri yerine medyan kullanıldığında 1,157 ve 1,151 oldu. Odada 0,658 ve 0,973 değerleri 0,664 ve 0,979 oldu. Çevrimli veride fark küçük.

## Su ölçümünde ağın katkısı

[Aynı izleyiciyle karşılaştırma](cift.json) · 349 kare, 42 görsel cetvel etiketi. Tüm satırlar aynı dolumun farklı işlemleridir. Başarı eşiğini tek başına vermek farkı gizler.

| Ağ çıktısı | Okuma | ±0,3 cm | MAE (cm) | İlk eşik (sn) |
|---|---:|---:|---:|---:|
| Güncel | 330 | 41 | 0,1137 | 50,2 |
| Sabit −24 | 323 | 39 | 0,1289 | 53,6 |
| Sabit 0 | 323 | 40 | 0,1292 | 49,2 |
| 5 kare gecikmeli | 326 | 40 | 0,1198 | 51,0 |
| 25 kare gecikmeli | 325 | 37 | 0,1382 | 53,8 |

Güncel ağ ile sabit −24 karşılaştırmasında ikisi de ±0,5 cm içinde 42/42 aldı. Ortalama hata %11,8 azaldı. Güncel ağda ilk ön uyarı 41,6 sn, sabit −24 ile 40,0 sn. Her ölçüt iyileşmedi. Aynı videonun ardışık etiketleri bağımsız olmadığı için sonuçları başka dolumlara genellemiyoruz.

| Sürüm | Cihaz ve girdi | Sonuç |
|---|---|---|
| V7.0 | [O1-11 CPU, yapay su ve canlı ortam](../v7/o1-cpu.json) | 59,13 ms ortanca, yapay görüntü üretimi dahil |
| V7.1 | [Mac CPU, takım değerlendirme betiği](su.json) | 500 kare içinde görünür 430/430, MAE 0,0814 cm. Susuz 60 ve kapalı 10 karede ölçüm yok |
| V7.1 | [Mac CPU, yapay dolum ve oda kaydı](sim.json) | 600/600 okuma, MAE 0,0263 cm. 12 cm geçişi 19,604 sn, bildirim 19,8 sn |
| V7.1 | [Mac CPU, A3K ve oda kaydı](es.json) | 349 ağ çağrısı, 330 okuma, 71 ortam örneği. Su işlem p95 8,29 ms, ortam p95 4,19 ms |

[Zamanlı ortam çıktısı](es.jsonl) 1 Hz arşiv oynatımıdır. Görüntü ve ortam aynı fiziksel olayı temsil etmez. Eşzamanlı deneyin su süresi ölçüm ve takibi kapsar. Referans hazırlığı, bekleme ve tarayıcı çizimi kapsam dışıdır.

## Kayıp veri ve pompa

- Kamera donması senaryosunda 10. saniyede tekrarlanan kare 12. saniyede geçersiz sayılır. Birebir aynı kare denetlenir. Sıkıştırma gürültüsü olan donmalar gözden kaçabilir.
- Bir kanal kaybolduğunda diğer kanalın kritik uyarısı görünür kalır. Canlı O1 ile tarayıcı kamerasının aynı yerde olduğu varsayılmaz. Sensör hatasında tahmin geçmişi sıfırlanır. Sanal fanın önceki durumu en fazla üç saniyelik kesintide korunur.
- [Kapalı çevrim simülasyonunda](pompa.json) 6 saniye görüntü kaybı, 0,81 cm/sn giriş ve 1,2 cm/sn tahliye varsayımıyla tepe seviye anında askıya almada 17,07 cm, en çok 10 saniye devam deneyinde 12,32 cm oldu. İkinci davranış yalnız eğitim dizinindeki deneyde bulunur. Gerçek pompa kapasitesi, kuru çalışma ve arıza koşulları sınanmadı.

## Yeniden üretim

Takım klasöründe, boş bir çıktı diziniyle çalıştırın. JSON ve JSONL çıktıları için yeni ad seçin.

```bash
OUT=$(mktemp -d)
AQUA_MOTOR=cpu python3 -B -m unittest discover -s tests
CIKTI_DIZINI="$OUT/su" AQUA_MOTOR=cpu bash degerlendir.sh
python3 -B training/iklim_tekrar.py
python3 -B training/isinma_sina.py
python3 -I -B training/iklim_ag_ablasyon.py . "$OUT/ag.json"
python3 -I -B training/cift_karsi.py . "$OUT/cift.json"
python3 -I -B training/kapali_cevrim.py . "$OUT/pompa.json"
python3 -B training/ida_sina.py --seconds 120 --out "$OUT/sim.jsonl"
python3 -B training/o1_eszamanli.py --su cpu --ortam arsiv --tur 1 --out "$OUT/es.json"
```

Sıradaki deney yeni bir O1 oturumunda aynı kodu ve eşikleri sabit tutarak daha uzun bir sensör kaydını saklamak. CPU ve TIDL8 su yolunu aynı A3K ile ayrı ölçmek gerekir. Her koşuda ortam sensörü farklı zamanlarda örnekleneceği için iki koşunun tahmin hatalarını karşılaştırmak için aynı kaydı yeniden oynatın. Mevcut video yalnız önceki su sürümünü gösteriyor.
