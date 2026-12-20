# Sıfır Faz: Basit tıklatma kafası

Ray, mil, rulman, motor ve şablon yok. **Tek parça bir kafa** (≈ 10 g), **bir vurucu kol** (≈ 1,6 g) ve **küçük bir temas
başlığı** var. Kafayı elle hücreden hücreye taşırsınız. Paneldeki kurşun kalem çizgileri her seferinde aynı yere
koymanızı sağlar.

![kafa](onizleme/kafa_yakin.png)

## Nasıl çalışır

- **Panel:** 200 × 200 mm. Masada 4 lastik pede konur. Panelin üstüne hücre merkezlerinden geçen çizgiler kurşun kalemle
  çizilir: x ve y = ±15, ±45, ±75 mm, yani 6 × 6 hücre, hücre aralığı 30 mm. Gönye ve cetvel yeterli.
- **Kafa üç noktaya basar:** arkadaki iki yapışkanlı lastik ayak ve önde piezo diskin temas başlığı. Temas başlığını panele
  kafanın kendi ağırlığı bastırır (≈ 18 g). Yay ve kaldırma servosu gerekmez, çünkü kafa panelin üstünde kaydırılmaz,
  kaldırılıp konur.
- **Hizalama:** Plakanın ön kenarında (x = 0) ve sol kenarında (y = 0) birer V çentiği var. İki çentiği hücrenin iki kalem
  çizgisine oturtun. Bilye tam o hücrenin merkezine vurur, sensör 20 mm ileride panele değer.
- **Vuruş:** SG90 kolu dinlenme açısından (yataydan 30° yukarı) 25,2° aşağıya kadar döndürür. Rijit kol bilyeyi panele
  2,5 mm kala durdurur. Kolun ucundaki ince yaprak yay esneyip bilyeyi panele vurdurur ve geri sektirir. Bu sayede servo
  panele hiç bastırmaz.
- **Denge:** Servo kafanın sağında olduğu için sol taraftaki pime 2 adet M8 somun takılır. Bu ağırlık kafayı dengeler ve
  temas başlığına düşen yükü belirler. Temas başlığına düşen yükü artırmak isterseniz somun ekleyip `nut_count`
  değerini güncelleyin. Somun sayısını bir kez seçin ve veri toplarken değiştirmeyin.

## Baskı

| STL | Adet | Filament | Not |
|---|---|---|---|
| `kafa.stl` | 1 | ≈ 10 g | Plaka tablada. Duvar ve pim dik basılır. |
| `vurucu_kol_t16.stl` | 1 | ≈ 1,6 g | Vuruş zayıfsa `t12`, kol fazla esniyorsa `t20` dosyasını deneyin. |
| `temas_basligi_x6.stl` | 1 plaka | < 0,5 g | 1 kullanılır, 5 yedek. |

Toplam **≈ 12 g**. Malzeme: PETG en iyisi (kolun yaprak yayı esnek kalır), PLA da olur. Ayarlar: 0,2 mm katman,
3 duvar, %25 doluluk, **destek kapalı**. Tek köprü, servo penceresinin üstündeki 12,8 mm'lik kısımdır.

## Satın alınanlar

| Parça | Adet |
|---|---|
| SG90 servo | 1 |
| DFRobot DFR0052 piezo sensör kartı | 1 |
| 10 mm çelik bilye | 1 |
| Lastik ped Ø15 × 3 (panelin altı) | 4 |
| Yapışkanlı lastik ayak Ø10 × 3 (kafanın altı) | 2 |
| M8 somun (karşı ağırlık) | 2 |
| M3 × 8 vida (sensör kartı) | 2 |
| Arduino Nano/Uno, 5 V adaptör, kablolar | 1 |

## Montaj

1. SG90'ı gövdesi duvardaki pencereden geçecek şekilde takın ve kulaklarından servoyla gelen vidalarla sabitleyin.
2. Temas başlığını piezo diskin tam ortasına yalnızca merkezden yapıştırın (japon yapıştırıcısı). Kartı, disk aşağı bakacak
   ve başlık deliğin içinden çıkacak şekilde cebe oturtun, 2 × M3 ile vidalayın.
3. İki lastik ayağı plakanın altındaki arka çubuğa yapıştırın: x = ±19, y = −19 (vuruş noktasına göre).
4. Bilyeyi kolun ucundaki yuvaya bastırın (bir damla yapıştırıcı). Arduino'dan servoyu 90°'ye (`ACI_HAZIR`) getirin.
   Kolu horn'a, yataydan 30° yukarı bakacak şekilde 2 vidayla takın. `ACI_VUR = 145` ile deneyin. Servo ters yöne
   dönüyorsa 35 yapın.
5. Pime 2 M8 somun takın. Kafayı düz bir yüzeye koyun: üç noktası da yere değmeli, kafa sallanmamalı.
6. Paneli pedlerin üstüne koyun, hücre çizgilerini çizin.

## Kontroller

`python araclar/uret.py` STL'leri ve önizlemeleri üretir, kontrolleri çalıştırır ve sonucu [`kabul_raporu.md`](kabul_raporu.md)
dosyasına yazar. Gerekenler: OpenSCAD 2021.01 ya da üstü, `pip install numpy trimesh manifold3d`.

- Vuruş anında ve dinlenmede hiçbir parça başka bir parçayla ya da panelle çakışmıyor.
- Bilye tam hücre merkezine vuruyor. En kenar hücrede de iki ayak ve temas başlığı panelin içinde kalıyor.
- Dinlenmede bilye panelden 34 mm yukarıda. Plakanın altı panelden 3 mm yukarıda.
- Yük dağılımı (2 somunla): sol ayak ≈ 8 g, sağ ayak ≈ 13,5 g, temas başlığı ≈ 18 g. Üç yük de pozitif, yani kafa
  devrilmez. Bu değerler baskı kütlesi tahminine dayanır; kafayı basınca mutfak tartısıyla doğrulayın.
- Bütün ölçüler `params.scad` içinde. `[ÖLÇ]` işaretli değerler (sensör kartı, disk, SG90, ped kalınlığı) parçalar gelince
  ölçülüp girilmeli.

## Bilinen sınırlar

- **Tekrarlanabilirlik:** Kafayı kalem çizgisine gözle hizalıyorsunuz, yani yaklaşık ±1 mm. Hücreler 30 mm olduğu için bu
  yeterli. Ama raylı düzenek kadar kesin değil.
- **Temas kuvveti düşük:** Temas başlığına yalnızca ≈ 0,18 N düşüyor. `sinyal_kontrol.py` zayıf sinyal gösterirse somun
  ekleyin.
- **Ayaklar panele değiyor:** Ayaklar vuruş noktasının 19 mm arkasında ve kafayla birlikte hareket ediyor. Bu yüzden
  ayakların etkisi her hücrede aynı. Lastik ayaklar servonun titreşimini de keser.
- **Panel boyutu değişti:** Yazılım 6 × 6 ızgaraya geçirildi (`src/veri.py`, `IZGARA = 6`). `test-seti/` sentetik
  olarak 6 × 6 yeniden üretildi.
