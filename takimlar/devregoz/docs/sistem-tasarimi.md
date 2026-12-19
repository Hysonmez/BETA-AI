# Sistem tasarımı

Kamera masaya yukarıdan bakar, O1'e USB ile bağlıdır. O1 görüntüyü kendi içinde işler ve sonucu yerel bir sayfada gösterir. Aşağıda kurulum, verinin izlediği yol, uygulamanın karar akışı ve modelin nasıl çalıştığı sırayla anlatılır.

Yazılım modülleri ve iş parçacıkları: [mimari.md](mimari.md). Paketler: [haberlesme.md](haberlesme.md). Darboğazlar: [performans.md](performans.md). Bu belge fiziksel kurulumu, bağlantıları, veri miktarlarını ve modelin nasıl çalıştığını anlatır.

## Fiziksel kurulum ve bağlantılar

```mermaid
flowchart LR
  ADP["USB-C PD adaptör<br/>9 V / 3 A"] -- "USB-C, güç" --> O1
  CAM["Logitech Brio 100<br/>kolda, dik aşağı bakar"] -- "USB-A, USB 2.0 480 Mbit/s" --> O1["T3 Gemstone O1"]
  CAM -. "yaklaşık 42 cm" .-> BRD["İncelenen kart<br/>beyaz zemin"]
  O1 -- "Ethernet 1 Gbit/s, tam çift yönlü" --> MDM["Modem / anahtar"]
  MDM -- "yerel ağ" --> PC["Bilgisayar, tarayıcı"]
```

| Büyüklük | Değer | Kaynak |
|---|---|---|
| Kamera merceği ile zemin arası | yaklaşık 42 cm | kurulumda ayarlandı, cetvelle doğrulanmadı |
| Modelin gördüğü alan | yaklaşık 16 × 16 cm | hesap: 133 mm'lik NUCLEO kartı görüntüde yaklaşık 594 piksel, alan 720 piksel |
| Zemindeki çözünürlük | yaklaşık 4,5 piksel/mm (model girişinde 4,0) | aynı hesap |
| Kamera açısı | dik, yukarıdan | yüksek parçalar kenarda birkaç piksel dışa kayar |

Uygulama çalışırken internet gerekmez. Ethernet yalnız SSH ve sayfa içindir; kablo çıkarsa kartta tespit sürer, sayfa kesilir. Kart isteğe bağlı olarak bilgisayara USB ağı üzerinden de bağlanabilir.

## Veri yolu: biçim, boyut, hız

| Adım | Veri | Bir kare | Saniyede |
|---|---|---|---|
| Kamera → O1 (USB 2.0) | MJPEG 1280×720 | 41 KB (boş masada ölçüldü) | 1,2 MB, yaklaşık 10 Mbit; hat sınırı 480 Mbit/s |
| JPEG çözme sonrası, DDR | uint8 BGR 1280×720×3 | 2,76 MB | 82,9 MB (hesap) |
| Kırpma | uint8 BGR 720×720×3 | 1,56 MB | tespit hızında |
| Model girişi, A53 → C7x (paylaşılan DDR) | float32 1×3×640×640 | 4,92 MB | 14 tespitte 69 MB (hesap) |
| Model çıkışı | `dets` N×5 float32, `labels` N | en çok 200 satır | - |
| İşlenmiş tespit | float64 N×6 | canlı eşikte birkaç düzine satır | - |
| Sayfaya giden görüntü | JPEG 720×720 | 63-78 KB | 30 karede 1,9-2,3 MB, yaklaşık 15-19 Mbit (hesap) |
| Sayfaya giden durum | JSON | yaklaşık 1,5 KB | 300 ms'de bir |

"Hesap" satırları boyut × hız çarpımıdır.

## Çalışma akışı

```mermaid
flowchart TD
  A[Başla] --> B{Model dosyalarının<br/>SHA256'sı doğru mu?}
  B -- hayır --> X1[Çıkış 2: yapılandırma hatası]
  B -- evet --> C{TIDL oturumu açıldı mı?}
  C -- hayır --> X2[Çıkış 3: hızlandırıcı yok]
  C -- evet --> D[Kamerayı aç, pozlama ayarını kilitle]
  D --> E{10 sn içinde kare geldi mi?}
  E -- hayır --> X3[Çıkış 6: kamera yok]
  E -- evet --> F[En yeni kareyi al]
  F --> G[Kes, küçült, tensöre çevir]
  G --> H[C7x/MMA'da çalıştır]
  H --> I[Eşik 0,50 ve tek parça tek etiket]
  I --> J[Son 1 saniyenin ortanca sayımı]
  J --> K{Eşleşme ≥ 0,65 ve<br/>ikinciden 0,10 önde mi?}
  K -- evet --> L[Kart adı, eksik ve fazla]
  K -- hayır --> M[Bilinmeyen kart, yalnız sayım]
  L --> F
  M --> F
  F -- 1 sn kare yok --> R[Kamerayı 0,5 / 1 / 2 sn arayla yeniden aç]
  R --> F
```

## Model nasıl çalışır

```mermaid
flowchart LR
  I["640×640 görüntü"] --> B["CSPDarknet gövde<br/>özellik çıkarır"] --> N["PAFPN boyun<br/>küçük ve büyük ölçeği birleştirir"]
  N --> H1["80×80 ızgara<br/>küçük parçalar"]
  N --> H2["40×40 ızgara"]
  N --> H3["20×20 ızgara<br/>büyük parçalar"]
  H1 --> D["8.400 aday:<br/>4 kutu + 1 nesne + 14 sınıf"]
  H2 --> D
  H3 --> D
  D --> NMS["Sınıf başına NMS<br/>IoU 0,45, en çok 200"] --> O["dets, labels"]
```

1. Model görüntüyü tek geçişte işler. Her ızgara hücresi "burada bir parça var mı, kutusu nerede, sınıfı ne" sorusuna cevap verir.
2. Skor, nesne olasılığı ile sınıf olasılığının çarpımıdır.
3. Üst üste binen adaylardan en güçlüsü kalır. Bu eleme de hızlandırıcıda yapılır.
4. Kutular yatay ve dikey kenarlıdır. Kart eğik durduğunda kutu, parçayı tamamen içine alacak kadar büyür.
5. Ağırlıklar ve ara değerler 8 bit tam sayıya sıkıştırılır (INT8). İlk katman ile kutu ve skor çıkışları 16 bit tutulur; 8 bitte kutu boyutları birkaç sabit değere yuvarlanıyordu.

## Süre bütçesi (O1, 45 test karesi, ortanca)

| Adım | Nerede | ms |
|---|---|---|
| Görüntüyü hazırlama | A53 | 17,3 |
| Model | C7x/MMA | 26,8 (TI sayacı: 20,4) |
| Kutu çözme | A53 | 1,4 |
| Toplam | | 45,5 |

Aynı model yalnız işlemcide 1.462 ms sürer (20 görüntü, 3 tekrar): hızlandırıcı yaklaşık 54 kat hızlıdır.

## Bellek ve enerji

| Büyüklük | Değer |
|---|---|
| Uygulama belleği (RSS, canlı demo) | 293 MB |
| Linux'un gördüğü bellek | 2.577.680 KB |
| Derlenmiş ağ | 6,8 MB |
| Çip sıcaklığı, canlı demo | 71-75 °C |
| Bellek artışı, 10 dakika (ilk ve son dakika) | %1,7 |
| Enerji (W, mJ/tespit) | ölçülmedi |

Enerji ölçülmedi, çünkü O1'de güç sensörü yok ve harici USB-C güç ölçer kullanılmadı. Adaptörün 27 W değeri üst sınırdır, tüketim ölçümü değildir.
