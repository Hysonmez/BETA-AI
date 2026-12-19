# Sıfır Faz: Kompozit Panel Tarama Düzeneği (3D tasarım)

Elle kaydırılan XY kızak. Motor yok. Kafa her hücrede yaylı bir tırnakla "tık" diye yerine oturur. Takım kafasında iki
**SG90** var: biri vurucu kolu sallar, diğeri bir kamla piezo sensörü indirip kaldırır. Vurucu ile sensör arasındaki
mesafe her vuruşta aynıdır (20 mm).

![izometrik](onizleme/montaj_izometrik.png)

| Görünüm | Dosya |
|---|---|
| İzometrik / üst / ön / yan | `onizleme/montaj_izometrik.png`, `montaj_ust.png`, `montaj_on.png`, `montaj_yan.png` |
| Köşe hücreleri | `onizleme/kose_A1.png` (vuruş anı), `onizleme/kose_H8.png` (sensör yukarıda) |
| Takım kafası yakın plan | `onizleme/kafa_yakin.png` |
| Kabul kontrolleri | [`kabul_raporu.md`](kabul_raporu.md) |

## Dosyalar

| Yol | İçerik |
|---|---|
| `params.scad` | **Bütün ölçüler.** Diğer `.scad` dosyalarında sabit sayı yoktur (kontrol betiği bunu tarar). `[ÖLÇ]` işaretli değerler kumpasla ölçülecek. |
| `lib.scad` | Türetilmiş konumlar, yardımcı şekiller, satın alınan parça maketleri (SG90, LM8UU, mil, sensör kartı) |
| `parcalar/p*.scad` | Her baskı parçası ayrı dosyada. Dosyayı OpenSCAD'de açınca parça baskı yönünde görünür. |
| `assembly.scad` | Tam montaj. Hücre ve durum: `show_cell`, `show_sensor_up`, `show_hammer` (ya da `-D cell=[7,7]`) |
| `stl/` | Baskıya hazır STL'ler. Hepsi tablaya yatırılmış ve desteksiz basılacak yönde. |
| `araclar/uret.py` | STL + PNG üretir, kabul kontrollerini çalıştırır, `kabul_raporu.md` dosyasını yazar |

Yeniden üretmek için: `python araclar/uret.py`. Gerekenler: OpenSCAD 2021.01 ya da üstü, `pip install trimesh manifold3d numpy`.
`params.scad` dosyasında bir değeri değiştirdikten sonra bu komutu çalıştırın. Bütün STL'ler yeniden üretilir ve
64 hücrelik çakışma kontrolü tekrarlanır.

## Baskı parçaları

| # | STL | Adet | Malzeme | Not |
|---|---|---|---|---|
| P1 | `p1_uc_blogu_on_sol`, `_on_sag`, `_arka_sol`, `_arka_sag` | 1'er | PLA/PETG | Dik basılır. Ön bloklarda NEMA17 yüzü, arka bloklarda GT2 avara deliği, sağ bloklarda Y cetveli kulağı var |
| P2 | `p2_kose_destegi` | 4 | PLA/PETG | Aynı parça 4 köşeye döndürülerek takılır |
| P3 | `p3_y_kizagi_sag`, `p3_y_kizagi_sol` | 1'er | **PETG** | Dik basılır (+Y yukarı). Sağdakinde Y tırnağı rafı ve NEMA17 deliği, soldakinde avara deliği var |
| P4 | `p4_kafa_tasiyici` | 1 | **PETG** | Yan yatık basılır (rulman yuvaları dikey) |
| P5 | `p5_takim_plakasi` | 1 | PLA/PETG | **Ters** basılır (flanş tablada). Bütün duvarlar flanştan yukarı yükselir |
| P6 | `hammer_arm_t12`, `_t16`, `_t20` | 1'er | **PETG** | Üçünü de basın, denemeyle birini seçin. Yaprak yay tablaya yatık durur |
| P7 | `p7_sensor_kizagi` | 1 | PLA/PETG | |
| P8a | `p8_x_cetvel_a/b`, `p8_y_cetvel_a/b` | 1'er | PLA/PETG | Ortadan kırlangıç kuyruğu + M3 ile birleşir |
| P8b | `p8_sg90_kam` | 1 | PLA/PETG | Servo ters yönde dönüyorsa `p8_sg90_kam_ayna` dosyasını basın |
| P9 | `detent_t12`, `_t16`, `_t20` | 2'şer | **PETG** | Yan yatık basılır. Önce `t16` deneyin |
| P10 | `p10_temas_basligi_x6` | 1 plaka | PLA/PETG | 1 kullanılır, 5 yedek |
| P11 | `p11_kablo_kelepcesi_x2`, `p11_arduino_tablasi` | 1'er | PLA/PETG | |

### Baskı ayarları (Bambu Studio)

| Parça | Malzeme | Katman | Duvar | Doluluk |
|---|---|---|---|---|
| P3, P4, P6, P9 (esnek ve kayan parçalar) | PETG | 0,2 mm | 4 | %40 |
| P1, P2, P5, P7, P8, P10, P11 | PLA veya PETG | 0,2 mm | 3 | %25 |

- **Destek: kapalı.** Bütün parçalar desteksiz basılacak yönde dışa aktarıldı. Yatay büyük delikler (8 mm mil, 5 mm avara)
  damla uçludur. Kalan aşağı bakan yüzler kısa köprülerdir: M3 delik tavanları, somun cepleri ve kanal üstleri. En uzun köprü,
  P5'teki kaldırma servosu penceresinin üstündedir (≈ 23 mm). Yüz alanları rapordaki tabloda yer alıyor.
- STL'ler zaten doğru yönde. Bambu Studio'da "otomatik yönlendir" kullanmayın.
- Kaçınılmaz durumlar: P1 dik ve 125 mm yüksek. Kenar (brim) 5 mm kullanın. P3 92 mm yüksek. Cetveller 202–213 mm boyunda
  ve tablaya çapraz değil düz sığar.
- Yazıcı: Bambu A1 / P1S / P1P için 256 mm tabla var. Şartnamedeki 220 × 220 × 200 sınırı esas alındı.

**Önce test baskısı:** P6 (`t16`), P7 ve P5'i basın. SG90'lar, sensör kartı ve kızağın kanaldaki kayışı oturuyor mu bakın.
Sonra diğer parçalara geçin.

## Satın alınan parçalar ve vidalar

| Parça | Adet |
|---|---|
| SG90 mikro servo (vurucu + sensör kaldırma) | 2 |
| DFRobot DFR0052 piezo titreşim sensörü (ya da eşdeğeri) | 1 |
| LM8UU lineer rulman | 8 |
| 8 mm krom mil, 420 mm (Y) / 380 mm (X) | 2 / 2 |
| 10 mm çelik bilye | 1 |
| Tükenmez kalem yayı (Ø 4–5, boy ≈ 20, **sıkışık boyu ≤ 7 mm**) | 1–2 |
| Lastik ped Ø15 × 3 | 4 |
| Taban levhası 450 × 450 × 12 (kontrplak/MDF) | 1 |
| M4 × 16 vida (ya da 4 mm ağaç vidası): P1 × 8, P2 × 8, tabla × 4 | 20 |
| M3 × 30 + somun: P1 mil kelepçesi × 4, P3 rulman kelepçesi × 4 | 8 |
| M3 × 8 (ya da M3 setskur): P3 X mili sıkıştırma | 4 |
| M3 × 10: P5 → P4 | 4 |
| M3 × 12: tırnaklar × 4, kelepçeler × 4, sensör kartı × 2 | 10 |
| M3 × 20: cetvel uçları | 8 |
| M3 × 12: cetvel birleşimi | 2 |
| M3 × 6: Arduino Uno | 4 |
| SG90 kulak vidası (servoyla gelir) / horn vidası | 4 / 4 |
| Arduino Nano/Uno, 5 V 3 A adaptör, kablolar | 1 |

## Montaj sırası

1. Taban levhasının merkezini ve 35 mm'lik hücre ızgarasını kalemle çizin.
2. **P2** köşe desteklerini panel tam ortada kalacak şekilde vidalayın, pedleri cebe yapıştırın. Panelin rahat oturup çıktığını
   deneyin (çit ile panel arası 0,5 mm).
3. **P1** uç bloklarını vidalayın (sağ blokların kulakları dışarı bakmalı). Y millerini takın, kelepçe vidasını sıkın.
   Millerin paralelliğini iki uçtan ölçün (390 mm).
4. **LM8UU**'ları P3'e (ikişer) ve P4'e (dörder) bastırın; ortadaki halkaya dayanmalılar. P3'te alttaki 2 M3'ü hafifçe
   sıkın. X millerini P4'ten geçirip P3'lerin yuvalarına sokun ve üstteki M3 ile sabitleyin. Köprüyü Y millerine geçirin:
   elle itince takılmadan kaymalı.
5. **P5**: Vurucu SG90'ı arka duvara, kaldırma SG90'ını yan duvara gövdesi pencereden geçecek şekilde takın, kulaklardan
   vidalayın. **P7**'yi T-kanalına alttan sokun, kalem yayını kızaktaki cebe koyun. Yay, kızağı kapağa karşı aşağı iter.
   **P10**'u diskin tam merkezine yalnızca ortadan yapıştırın. Kartı diski aşağı bakacak şekilde P7'ye 2 M3 ile bağlayın.
6. **Servo açıları (Arduino'dan, horn takmadan önce):**
   - Kaldırma servosunu 0°'ye getirin. **P8b** kamını horn'a 2 vidayla, kamın taban dairesi (en dar kısmı) tam yukarıya,
     pime bakacak şekilde takın; rampa +Y'ye (ön duvara) doğru uzanmalı. 0°'de pim kamdan 1 mm boşta kalmalı, sensör
     panele değmeli. 90°'de sensör 12 mm kalkmalı. Servo ters yönde dönüyorsa kamın ayna sürümünü kullanın.
   - Vurucu servosunda **dinlenme** açısı yataydan 30° yukarı (bilye panelin 45 mm üstünde), **vuruş komutu** yataydan
     26,4° aşağıdır. Bu açıda rijit kol bilyeyi panele 2,5 mm kala durdurur. Yaprak yay esneyip bilyeyi panele vurdurur ve
     geri sektirir. Kol 30°'de (yaprak yay esnemiş hâlde) bilyeyi tam hücre merkezine değdirir.
   - **P6** kolunu horn'a 2 vidayla takın, bilyeyi tutucuya bastırın (bir damla japon yapıştırıcısı).
7. **P5**'i P4'ün altına 4 × M3 × 10 ile bağlayın. **P11** kelepçelerini P4'ün üstüne vidalayın.
8. **Cetveller:** Parçaları ortadaki kırlangıç kuyruğundan birleştirin. Y cetvelini sağ blokların kulaklarına, X cetvelini
   P3'lerin arka kulaklarına vidalayın. **P9** tırnaklarını sağ P3'ün rafının altına ve P4'ün +Y yüzüne vidalayın.
9. **Hizalama:** Kafayı D4 hücresine getirin, kolu elle indirin. Bilye hücre merkezine değmiyorsa cetveli oval deliklerden
   kaydırın (±3 mm). Aynısını A1 ve H8 için tekrarlayın.
10. Kabloları kelepçelerden geçirin. Arduino'yu tablaya, tablayı taban levhasının arka sol köşesine vidalayın.

Cetvel etiketleri, çentiğin yanında durur ve tırnak burnunun gösterdiği hücreyi belirtir. Kafa merkezi ile tırnak burnu
arasında 35 mm vardır, yani tam bir hücre aralığı. Bu yüzden çentikler hücre merkezlerinden bir hücre kaymış görünür.
Etiket her zaman burnun altındaki hücrenin adıdır.

## Şartnameden ayrılan noktalar (ve nedenleri)

| Konu | Şartname | Bu tasarım | Neden |
|---|---|---|---|
| Vurucu servo | MG996R | **SG90** | Kullanıcı kararı: iki servo da SG90. Kol 45 mm, bilye 4 g; SG90 (1,8 kg·cm) yeterli. Vuruş enerjisi MG996R'den düşük. Yaprak yay ve momentum bunu telafi eder; zayıf kalırsa `hammer_arm_t12` deneyin. |
| Kaldırma servosu yeri | Kızağın "hemen üstünde" | Kızağın **yanında** (+X), mili X'e paralel | Kam pimi alttan kaldırmalı, yani mil pimin altında olmalı. Üstte duran bir servo pimi ancak kancayla tutabilirdi, o da pimin üstünden kayardı. |
| Cetvel kesiti | 12 × 15 I-profil | 12 × 15 **dolu dikdörtgen** | I-profilin flanşları çentik ve etiket yüzünü bölüyordu ve desteksiz basılamıyordu. Dolu kesit %25 dolulukla hafif kalır ve daha az sarkar. |
| Çentik konumu | Hücre merkezleri | Hücre merkezi + 35 mm | Tırnağın tabanı kızağın gövdesine sığsın diye burun kafa merkezinden 35 mm (bir hücre) ötede. Konum tekrarlanabilirliği değişmez. |
| Köşe desteği yüksekliği | 17 mm | **18,5 mm** | 1,5 mm cepli 3 mm pedle panel altı tam 20 mm'de kalsın diye. |
| P3 rulman tutma | Zip-tie / M3 | Alttan yarıklı C-yuva + 2 × M3 | Kapalı yuvada zip-tie sıkamıyordu. |
| P1 boyu | Y = ±(195…215) | Y = ±(185…215) | 25 mm derin mil yuvası 20 mm'lik bloğa sığmıyordu. Mil uçları ±210'da. |
| Yay stroku | 12 mm | 12 mm, ama yay yukarıda **7 mm**'ye sıkışır | 20 mm'lik kalem yayının sıkışık boyu 7 mm'den uzunsa servo zorlanır. O durumda `sensor_lift = 10` yapın: sensör yine panelden 10 mm (≥ 6) uzakta kalır. |

## Baskıdan önce kumpasla ölçülecekler

`params.scad` içinde `[ÖLÇ]` ile işaretli değerler (listesi `kabul_raporu.md` dosyasında):

1. Sensör kartı: en, boy, kalınlık, delik çapı ve aralığı, konnektör tarafı, kart üstü bileşen yüksekliği.
2. Piezo disk: çap, kalınlık, kartın hangi yüzünde olduğu ve merkezinin kart merkezine göre konumu (`sensor_disk_off`).
   **Not:** Disk kartın üst yüzündeyse ya da ayrı kabloyla bağlıysa P7 cebi değişir. Bunu bana bildirin.
3. İki SG90: gövde ölçüleri, kulak yüksekliği ve delik aralığı, milin gövde ucuna mesafesi, horn kalınlığı ve delik yarıçapları.
4. Kompozit panelin gerçek kalınlığı (`panel_t`).
5. LM8UU dış çapı (14,9–15,1).

Ölçtüğünüz değerleri girdikten sonra `python araclar/uret.py` komutunu çalıştırın. Kontroller yeşilse son baskıyı alın.

## İleride motor eklemek için bırakılanlar

- P1 ön bloklarında NEMA17 yüzü (31 mm M3 deseni). Arka bloklarda Ø5 GT2 avara deliği (Y ekseni için).
- Sağ P3'ün dış yüzünde NEMA17 deseni, sol P3'te dikey Ø5 avara deliği (X ekseni için).
- P3'ün üstünde ve P4'ün üstünde dişli GT2 kayış ucu yarıkları.
