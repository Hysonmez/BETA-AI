# Bilinen sınırlamalar

1. **Gerçek O1 doğrulaması kısmi.** 2026-12-11'de organizatörün uzaktan erişim kartında resmî `calistir.py`
   (TIDL, `basarili`, macro F1 0,9499), TIDL ve CPU gecikmesi, canlı ICM-20948 okuma, öz-test tepkisi, demo provası,
   servis + MAVLink ve 15 dakikalık dayanıklılık testi ölçüldü ([`benchmarks/o1_2026-12-11/`](../benchmarks/o1_2026-12-11/README.md)).
   2026-12-14'te `main`'in temiz klonundan resmî koşu (`basarili`, `commit_disi_degisiklik: false`), 240 s FIFO
   okuma testi ve önceki demo videosu çekimi yapıldı ([`benchmarks/o1_2026-12-14/`](../benchmarks/o1_2026-12-14/OZET.md));
   teslim videosu v2 2026-12-18'de çekildi ([`benchmarks/o1_2026-12-18/`](../benchmarks/o1_2026-12-18/OZET.md)).
   Kart masada hareketsizdi ve uzaktaydı: **fiziksel titreşim ya da darbe, gerçek bir İHA üzerinde çalışma ve
   15 dakikadan uzun ısınma etkisi kartta doğrulanmadı**; demo videosu uzaktan erişim kartının ekran kaydıdır
   (https://youtu.be/hIH9HSZU5as; önceki video https://youtu.be/DUqiuAoEDVY tarihçe; [BLOCKERS.md](BLOCKERS.md) B5).
   Doğruluk ve izleme katmanlarının sayıları (test seti dışındakiler) O1 dışı ortamlardandır. Edge AI paketi
   kartta hazır değildi; oturumda `apt` ile kuruldu ve kart bir kez yeniden başlatıldı. 2026-12-15'te eklenen yazılım
   sensör zinciri (ADR-0023, md. 8) ve TIDL ölçekleme sondaları (ADR-0025, md. 29) aynı gün O1'de birer kez ölçüldü
   (tek oturum, hareketsiz kart): zincir kart denetimini geçmedi, ölçekleme sondaları eğitilmemiş gecikme
   sondalarıdır (`benchmarks/o1_2026-12-15/`). Geniş model (ADR-0026, ADR-0028, md. 32), canlı sensör arızası
   enjeksiyonu (ADR-0029, md. 10) ve dinlenme tutarlılık izleyicisi (ADR-0030, md. 14) yalnızca kart dışında
   değerlendirildi (2026-12-16 oturumunda kart adımları süre nedeniyle atlandı). Sensör zinciri v2 (ADR-0027, md. 8)
   ve yük altında uçtan uca gerçek zamanlılık (ADR-0031, md. 33) 2026-12-16'da O1'de birer kez koşuldu
   (`benchmarks/o1_2026-12-16/`): v2 geçmedi, ADR-0031 kararı EKSİK. 2026-12-17'de (beşinci oturum,
   [`benchmarks/o1_2026-12-17/`](../benchmarks/o1_2026-12-17/OZET.md)) resmî koşu yine AYNI çıktı, ADR-0031 yeniden
   koşusu GEÇTİ (md. 33), ADR-0029 kart kapısı KALDI (md. 10), ADR-0030 kart betiği bilgi amaçlı 0 bayrak verdi
   (md. 14) ve hareketsiz kartta 45,9 dk'lık yanlış alarm ölçümü yapıldı (md. 10, md. 28); hepsi tek koşudur.
   2026-12-18'de (altıncı oturum, [`benchmarks/o1_2026-12-18/`](../benchmarks/o1_2026-12-18/OZET.md)) resmî koşu
   yine AYNI çıktı ve ADR-0034 FIFO varsayılanı kabul protokolü KALDI (md. 7; varsayılan `poll`'a geri alındı).
2. **Darbe sınıfı yarı sentetik.** Gerçek pencerelere modellenmiş şok eklenerek üretildi; ayırt edilmesi kolay
   (F1 ≈ 1,0) ve 3 sınıflı macro F1'i yukarı çeker. Bu yüzden `gercek_veri_macro_f1` ayrıca raporlanır. Stres testi
   (ADR-0020 (d), doğrulama pencereleri) sınıfın eğitimde görülmeyen kısa darbe biçimlerine genelleştiğini gösterdi
   (testere dişi, üçgen, çift vuruş, asimetrik ≥ 0,995), ama uzun tümsekte (40–100 ms) tespit 0,88'e iner ve
   jiroskop tepkisi genlikle ölçeklenirse %50 tespit noktası 0,683 g'dir. Tüm biçimler aynı süzgeç zincirinden
   geçti; gerçek vuruş kayıtlarıyla doğrulama yoktur (`benchmarks/dogrulama_2026-12-12/darbe_stres.json`).
3. **Alan farkı (İHA → masa).** Model uçan bir İHA'nın titreşimiyle eğitildi. Masada duran kart eğitim
   dağılımının dışında kalır: sentetik "masada duran kart" vekilinde seçilen model (E08yfw, üç tohum) pencerelerin
   400/400'ünü `abnormal_vibration` olarak sınıflıyor. Durağan durumda NORMAL kararı modelden değil, kural tabanlı
   boşta kapısından gelir (çıktıda `idle` etiketi). 30 Hz / 2 m/s² sinüs vekili %100 `impact_or_shock` olarak
   sınıflanıyor; bu yüzden masaya yerleştirilmiş bir fanın titreşimine verilecek sınıf garanti değildir ve kartta
   ölçülmeden bilinemez (`benchmarks/dogrulama_2026-12-09/dayaniklilik.json`, `bilinmeyen_oruntu.json`).
   Sentetik marj haritası (ADR-0020 (g)) bunu doğruladı: sınıflandırıcı fan genliği 0 dahil tüm hücrelerde
   pencerelerin %100'ünü titreşim diyor; boşta kapısı 25–35 Hz'de 0,15–0,2 m/s² genlikte bozuluyor
   (`benchmarks/dogrulama_2026-12-12/bosta_kapisi_marj.json`). Gerçek O1'nin masasında boşta kapısı bozulmadı:
   25 s canlı izlemede 234/234 pencere ve 15 dakikada tüm geçerli pencereler "boşta" (`benchmarks/o1_2026-12-11/`).
   Planlanan önlem kart üstü kayıtlarla başlık uyarlamasıdır (`tiny_aero record`, `training/device_update.py`,
   [ADR-0012](adr/0012-board-day-adaptation.md)); bu kayıtlar `test-seti/`'ne konmaz ve uyarlanmış model yalnızca
   demoda kullanılır (jüri modeli değişmez). Uyarlama UAV doğrulama başarısını sentetik denemede 0,928 → 0,906
   düşürdü; gerçek kayıtlarla etkisi kartta ölçülecek.
4. **Montaj varsayımı.** Dayanıklılık düz montaj (düzlem içi açı serbest, ters olabilir) için sağlandı. Tam 3B
   rastgele yönelimde doğrulama F1 0,743'tür.
5. **Küçük veri.** Uçuş başına yaklaşık 1 dakikalık havada kalma süresi var; doğrulama = 1 hatasız uçuş +
   1 motorun 2 uçuşu, test = 2 hatasız uçuş + 1 motorun 2 uçuşu. Güven aralıkları geniştir.
6. **TIDL INT8 logit doygunluğu.** Uç darbe pencerelerinde (normalize girişte 20–100σ) TIDL çıktısında bir logit
   yaklaşık −3,25'te doyuyor. Bu durum INT16'da ve kırpma ayarı kapatıldığında da sürüyor. Sınıf kararını nadiren
   etkiliyor (test argmax uyumu 0,983, F1 farkı ≈0,00005, yani 0,005 yüzde puanı). Gerçek O1'de de aynı kartta TIDL
   ↔ CPU argmax uyumu 0,9833, en büyük logit farkı 3,03 (`benchmarks/o1_2026-12-11/resmi_calistir/ozet.json`).
7. **Sensör okuma.** Varsayılan okuma kipi zamanlayıcıyla yoklamadır (`poll`, 375 Hz'de veri yazmaçlarını okuma);
   ICM-20948 donanım FIFO'su isteğe bağlıdır (`--imu-read-mode fifo` / `TINY_AERO_IMU_READ_MODE=fifo`). Okuma ayrı iş
   parçacığında, sınırlı kuyrukla yapılır. **Yoklama kipinin bilinen sorunu:** uzun koşularda örnek kaçırır (gerçek
   O1: 2026-12-11 15 dk'da %2,4, 2026-12-17 45,9 dk'da %4,0 geçersiz pencere ve 318 `SENSOR_INVALID` olayı; ADR-0029
   kapısı 2026-12-17'de bu yüzden K3'te KALDI; md. 28). **FIFO neden varsayılan değil:** 2026-12-18'de varsayılan
   `fifo` yapıldı ([ADR-0034](adr/0034-fifo-default-read-mode.md)), ama ön kayıtlı kart kabul protokolü aynı gün
   **KALDI**: A bölümünde (ADR-0029 kapısı FIFO ile yeni koşu) K1, K2, K4 ve K3 "önce" geçti, K3 "sonra" fazında
   geçersiz pencere 0 ve `SENSOR_INVALID` 0 iken **1 FIFO sıfırlaması pencereleyici tamponunu sıfırladı** ve K3 her
   `window_reset`'i alarm saydığı için kaldı. B bölümü (30 dk dinlenme öğren-izle, FIFO) **geçti**: 0 / 21.093
   geçersiz pencere, 0 anomali, 0 cihaz olayı, 4 FIFO sıfırlaması (100 s'de 0,22), 375,60 Hz
   (`benchmarks/o1_2026-12-18/OZET.md`). Ön kayıt gereği varsayılan `poll`'a geri alındı. Bu, yoklama kipinin daha
   iyi olduğu anlamına gelmez: kayıtlı kanıtla `poll` aynı protokolü daha geniş farkla geçemez (A: 2026-12-17'de K3
   141 / 27 geçersiz pencere; B: D2 sınırı %0,5 iken %4,0). Kartta en güçlü dinlenme kanıtı 2026-12-18'deki 30 dk'lık
   FIFO koşusudur. Bilinen FIFO riskleri sürer: koşu ortası FIFO sıfırlamaları (nedeni belirlenmedi, md. 8; 2026-12-18
   A koşusunda 1 / ≈ 435 s, B koşusunda 4 / 1.800 s); her sıfırlama birkaç örnek kaybettirir ve pencereleyici tamponunu
   sıfırlar (kullanıcıya görünen geçersiz pencere üretmedi). Hız arızası işleme 2026-12-18'de 30 dk'lık koşuda
   tetiklenmeden çalıştı ([SENSOR_INTEGRATION.md](SENSOR_INTEGRATION.md) §3b).
8. **Sensör zinciri farkı.** Eğitim verisi ArduPilot'un filtrelediği IMU loglarından geliyor (ivme 20 Hz, jiro
   46 Hz); kartta ICM-20948 DLPF'si (ivme 23,9 Hz, jiro 51,2 Hz) yakın bant genişliğine ayarlandı ama filtre
   türleri farklıdır. Modelin en çok dayandığı ~100 Hz bileşeni her iki zincirde de durdurma bandındadır, yani
   filtrenin bu banttan ne kadar sızdırdığına bağlıdır. Bu, kart üstündeki en büyük alan farkı riskidir ve kartta
   doğrulanmadı (kart hareketsizdi). DLPF öykünmesi (ADR-0020 (f), doğrulama pencereleri; kart ölçümü değildir)
   riski sayısallaştırır: eğitim süzgecinin yerine mevcut DLPF ayarı (23,9 / 51,2 Hz) konunca gerçek veri F1'i
   0,8938'den 0,7900'a iner; daha dar ayarlar (DLPFCFG 4–6) 0,46–0,62'ye düşürür
   (`benchmarks/dogrulama_2026-12-12/dlpf_taramasi.json`). Önlem olarak eğitim süzgecini yazılımda kopyalayan isteğe
   bağlı zincir eklendi (ADR-0023, `--sensor-chain ardupilot-1125`: yonga DLPF'si geniş, 1125 Hz'de 2. derece
   Butterworth 20 / 46 Hz, sonra 3'te 1 seyreltme). Aynı öykünmede bu zincir 0,7900 → 0,9031 verdi ve ön kayıtlı
   öykünme koşulunu (≥ 0,8738) geçti; aynı süzgeci 375 Hz'de uygulayan `ardupilot-375` 0,6204 ile geçmedi
   (`benchmarks/dogrulama_2026-12-16/dlpf_zincir.json`). Bu bir tutarlılık denetimidir, kart üstü doğruluk değildir.
   **O1 kart denetimi (2026-12-15, `scripts/board_chain_check.sh`) ön kayıtlı kural 2'yi geçmedi:** 600 s dinlenmede
   3 FIFO sıfırlaması + 1 okuma hatası (88 örnek düştü; koşul 0 / 0) ve süreç CPU'su %68,19 ↔ `dlpf` %31,55
   (+36,6 puan, sınır +10); geçersiz pencere 0 / 7031, hız, boşta oranı, `ANOMALY` 0 ve öz-test geçti
   (`benchmarks/o1_2026-12-15/sensor_chain/karar.json`). Aynı oturumdaki `dlpf` referansında da 2 FIFO sıfırlaması
   vardı. Bu yüzden canlı varsayılan `dlpf` kalır, eğitim/kart süzgeç farkı açık kalır ve zincirin kartta titreşim
   altındaki etkisi bilinmiyor ([SENSOR_INTEGRATION.md](SENSOR_INTEGRATION.md) §5b).
   Bu sorunlara yönelik isteğe bağlı v2 uygulaması (ADR-0027, `TINY_AERO_CHAIN_IMPL=v2`: kaynaşık ham boşaltma yolu,
   boşaltma başına 4 yerine 2 `ioctl`, FIFO olay günlüğü) simülatörde v1 ile birebir aynı çıkış verdi (E1), ama
   **O1 kart denetimini (2026-12-16) de geçmedi:** seçilen ayarla (SPI 1 MHz, boşaltma 12) 600 s dinlenmede 6 FIFO
   sıfırlaması (hepsi `misaligned`, 146 düşen örnek), süreç CPU'su %46,65 ↔ `dlpf` %30,83 (+15,82 puan, sınır +10;
   farkın +13,29 puanı spidev sistem süresi) ve öz-test çıkış 3 (ilk örnekten önceki bir açılış okuma hatası)
   (`benchmarks/o1_2026-12-16/zincir_v2/karar.json`). v2 CPU farkını v1'e göre +36,6'dan +15,8 puana indirdi,
   yeterli olmadı. 2026-12-16'da `misaligned` FIFO sıfırlamaları `dlpf` referansında da görüldü (4;
   adayda 6): bu oturumda iki zincirde de FIFO çerçeve hizası kaybedildi, nedeni (SPI, kart, sürücü) belirlenmedi.
   2026-12-15'te `dlpf`'de 2 sıfırlama vardı, nedeni kaydedilmedi (FIFO olay günlüğü v2 ile geldi). Varsayılan `dlpf` kalır; v2 isteğe bağlıdır. Sürücü 512 bayt üstü açılış FIFO sayısını
   açılış boşaltması yerine okuma hatası sayıyordu; 2026-12-17'de kart dışında düzeltildi (açılış boşaltması
   sayılır; [SENSOR_INTEGRATION.md](SENSOR_INTEGRATION.md) §6d), kartta henüz doğrulanmadı. 2026-12-16 kararı değişmez.
9. **Test seti erişim kaydı.** Bir uyumluluk denemesi sırasında, seçilmemiş E03 modeli test setinde bir kez
   çalıştırıldı ([EXPERIMENTS.md](EXPERIMENTS.md)). Bu sonuç hiçbir kararda kullanılmadı.
10. **Sensör arızaları modelde yok.** Donma, doyma ve zaman boşlukları kural tabanlı doğrulayıcıyla bulunur ve
    model başarımına katılmaz.
    Doğrulayıcının, tampon sıfırlamanın ve jiroskop sapma izleyicisinin canlı akışta doğru nedenle yakalandığı
    yalnızca kart dışında, gerçek sürücüyle benzetilmiş ICM-20948 akışında gösterildi; gerçek IMU verisinde hiç
    sınanmadı: canlı akışa yazılımda simüle arıza ekleyen yol (ADR-0029; enjekte örnekler `simule` etiketli,
    fiziksel sensör arızası değildir) benzeticide ön kayıtlı kapıyı geçti, ama ARM64 konteynerdeki
    gerçek zamanlı kuru çalıştırmada kaldı: ana makine zamanlamasından gelen zaman damgası boşlukları dinlenmede
    önce 10 / sonra 27 geçersiz pencere verdi ve kesinti adımını da bozdu. Kart koşusu
    (`scripts/board_sensor_fault_check.sh`, yoklama kipi) yapılmadı. Kartta temiz bir 120 s'lik yoklama kipi dinlenmesi,
    dolayısıyla kartta K3'ün geçmesi beklenmez: md. 28'deki 15 dakikalık yoklama kipi dinlenme testinde 54
    SENSOR_INVALID bölümü vardı (aralar 2,7–55 s) (`benchmarks/dogrulama_2026-12-16/sensor_ariza/`).
    **Kart koşusu 2026-12-17: KALDI** (`benchmarks/o1_2026-12-17/sensor_ariza/`): dört simüle arızanın dördü gerçek
    IMU akışında beklenen nedenle yakalandı (K1, K2, K4), ama beklendiği gibi K3 kaldı: arızalardan önceki 120 s'de 141
    geçersiz pencere / 36 `SENSOR_INVALID` olayı, sonraki 120 s'de 27 / 7 (`timestamp_gap`; örnek kaybı, FIFO
    sıfırlama 0; kesin neden incelenmedi). Aynı gün 45,9 dk'lık öğren-izle koşusunda anomali olayı 0, ama 318
    `SENSOR_INVALID` olayı ve pencerelerin %4,0'ı geçersizdi (sürücü: 20.246 kayıp, 20.019 geç, 66.431 yinelenen
    örnek; [`o1_2026-12-17/OZET.md`](../benchmarks/o1_2026-12-17/OZET.md)). Bunlar anomali alarmı değil sensör
    geçerlilik bayraklarıdır, ama sahada kullanıcıya görünür; sensör okuma yolu hâlâ zayıf halkadır.
    **FIFO ile yeni kart koşusu 2026-12-18 (ADR-0034 A): yine KALDI**
    (`benchmarks/o1_2026-12-18/fifo_varsayilan/sensor_ariza/`): K1, K2, K4 ve K3 "önce" geçti (0 geçersiz pencere);
    K3 "sonra" fazında geçersiz pencere 0, `SENSOR_INVALID` 0, ama 1 FIFO sıfırlaması pencereleyici tamponunu
    sıfırladı ve K3 her `window_reset`'i alarm sayar. 2026-12-17 kararı değişmez; bu ayrı bir koşudur (md. 7).
11. **Sağlık uyarısı öncü süre sağlamıyor.** Elimizdeki veride gerçek kademeli bozulma yok. Sentetik vekilde
    sınıflandırıcı arızayı %26,7 karışımda yakalıyor (92,07 s); sağlık uyarısı (kademeli düşüş) 94,89 s'de, yani
    alarmdan sonra geliyor. Sağlık indeksi şiddet/eğilim göstergesi olarak sunulur; "erken uyarı" iddiası yoktur.
12. **Açıklamalar sınırlı.** Eksen payları zayıflatma/kaldırma altında tutarlı, ama permütasyon ve gürültü
    testleriyle doğrulanmadı; darbe yönünde model örtmesi zayıf (%40), sinyal kanıtı güçlü (%99, sentetik
    darbelerde). Frekans açıklaması modelin rotor bandına (95–140 Hz) dayandığını gösterir; bu bant normal
    pencerelerde de baskındır (%76,2), dolayısıyla arızaya özgü bir imza değildir. Açıklama cümlesi fiziksel neden
    değil model duyarlılığı bildirir.
13. **Bilinmeyen örüntü dedektörü** küçük tek öznitelik kaymalarına (ör. jiroskop sapması, zayıf 30 Hz sinüs)
    duyarsız; eşik eğitim dağılımına göre seçildi ve yeni bir platformda yeniden fit edilmelidir.
14. **Jiro sapması** ilk 10 s boşta dönemindeki değere göre izlenir; kartta kalibrasyon doğrulanmadı.
    Ek olarak isteğe bağlı dinlenme tutarlılık izleyicisi (ADR-0030, `TINY_AERO_CONSISTENCY=1`, varsayılan kapalı)
    yerçekimi normunu, ivme ↔ jiroskop tutarlılığını ve takılı ekseni denetler. Ön kayıtlı sonucu olumsuzdur:
    ölçülebildiği yerde yanlış bayrak yok ve 40 enjeksiyonun 40'ı yakalandı, ama doğrulama uçuşunun üç IMU'sundan
    birinde dinlenme penceresi olmadığından kapsama koşulu sağlanmadı. Bias ↔ sıcaklık dalı gerçek veride hiç
    çalışmadı (kart kaydında sıcaklık yok); taban yalnızca ilk 3 s'de öğrenilir, uzun dinlenmede ısınma kayması
    ölçülmedi; kart betiği (`scripts/board_consistency_check.sh`) 2026-12-16'ya kadar koşulmadı
    (`benchmarks/dogrulama_2026-12-16/tutarlilik/`). 2026-12-17'de kartta 480 s dinlenmede 0 bayrak verdi (bilgi,
    karara girmez; tek koşu, hareketsiz kart; `benchmarks/o1_2026-12-17/tutarlilik/`).
15. **Kapsam dışı bırakılanlar.** Barometre/pusula füzyonu ve ArduPilot/JSBSim dijital ikizi bu teslimde yok:
    etiketli veri ve kart doğrulaması olmadan eklemek doğrulanamaz iddia olurdu.
16. **Kaynak izlenebilirliği.** `run.json` dosyalarında ve `manifest.extra` içinde `git_sha` "unknown"dır;
    sonuçlar modele yalnızca `onnx_sha256` (ve kontrol noktası SHA256'sı) ile bağlıdır. Köken notu: bugünkü
    `model/tinymotionnet.onnx` dosyasının SHA256'sı `model/manifest.json` → `onnx_sha256` ile aynıdır
    (`3f25a9a1…5031853`); bu dosya repoya `83f6449` commit'iyle (2026-12-10, v2 şiddet başlığı) girdi ve o tarihten
    beri değişmedi. Sonraki `67e98d4` yalnızca `manifest.json`'a alan ekledi, ONNX'e dokunmadı. İlk final model
    (v1, `a286798f…`) `2161a73` ile girmişti. Bu bağ git geçmişinden okunur (`git log -- model/`); modeli
    üreten eğitim koşusunun commit'i manifestte kayıtlı değildir. ADR-0026'nın altı aday koşusu da commit'i
    kaydetmedi (kod konteynere `.git` olmadan kopyalandı); ön kayıttan sonra koşulduklarını yalnızca dosya zaman
    damgaları destekler. Sonraki koşular için `TINY_AERO_GIT_COMMIT` ortam değişkeni yedeği eklendi.
17. **Hasar şiddeti uçuş koşullarıyla karışabilir.** Her motor için yalnızca bir %5 ve bir %10 uçuşu var; başlık
    hasar düzeyi yerine uçuşa özgü koşulları (batarya, rüzgâr) da öğrenmiş olabilir. Görülmemiş M4 motorunda
    FAULT_M4_10 pencerelerinin %32'si (60/187) `hafif` sayıldı (uçuş doğruluğu 0,679); baskın hata ağırın hafif
    sayılmasıdır. Şiddet yalnızca bu iki hasar düzeyi ve bu İHA için anlamlıdır; başka makinede kalibre değildir.
   Karıştırıcı kontrolleri (ADR-0020 (e)) bu riski doğruladı: negatif kontrolde üç sağlam uçuş, gömmeden dengeli
   doğruluk 0,7219 ile ayrılıyor (şans 0,333), yani gömme uçuş koşullarını belirgin biçimde kodluyor. Şiddet
   başlığının LOMO ortancası tohum 1 ile 0,5724 (0,3317–0,8272); üç tohumla (ADR-0033) tohum ortalamalarının
   ortancası 0,5524 (kat ortalamaları 0,3308–0,8416, M1 şansa yakın); test 0,802 yalnızca M3 katında aşılıyor
   (`benchmarks/dogrulama_2026-12-12/siddet_kontrolleri.json`,
   `benchmarks/dogrulama_2026-12-16/siddet_lomo_3tohum/siddet_lomo_3tohum.json`).
18. **Şiddette INT8 kaybı daha büyük.** x86 emülasyonunda `severity_logits` argmax uyumu 0,915 (`logits` 0,992);
    `test-seti/` şiddet macro F1'i 0,802 (FP32) → 0,789 (INT8 emülasyonu). Gerçek O1'de TIDL ile de 0,789 (doğruluk
    0,825; `benchmarks/o1_2026-12-11/resmi_calistir/ozet.json`).
19. **Cihaz tabanı uçuşlar arasında yanlış alarm verebilir.** Eğitim uçuşlarında NO_FAULT1'den öğrenilen taban,
    sağlam NO_FAULT2'de 5,1 epizot/dk (zamanın %5,6'sı) alarm verdi. Taban öğrenildiği koşula (yük, hız, montaj)
    bağlıdır; koşul değişince yeniden `learn` gerekir. Kartın elle oynatılması (sentetik 30° eğme) eğilme
    sırasında bir epizot üretir.
20. **Cihaz tabanının sabit eşikte duyarlılığı düşük olabilir.** Testte M4 arızalı uçuşlarında alarm süresi %5,8
    (%5 hasar) ve %2,4 (%10 hasar); pencere AUROC'u 0,937 olsa da sabit eşik (99,5. yüzdelik × 1,5) yanlış alarmı
    düşük tutmak için tutucudur. Sentetik masa senaryosunda 1× genliğin ×1,25 artışı yakalanmadı. Oturumlar arası
   eşik çalışması (ADR-0020 (c2), test dışı uçuşlar) iki yönü birden gösterdi: mevcut ×1,5 eşiği başka bir sağlam
   uçuşta 8,29 dakikada 22 yanlış alarm veriyor; yanlış alarm bütçesini sağlayan ×2,0'da arızalı uçuşlarda ortalama
   alarm süresi oranı 0,0529'a iniyor. Kanıt biriktiren CUSUM aynı bütçede 0,2739 veriyor; bu bir öneridir, çalışma
   zamanı değişmedi (`benchmarks/dogrulama_2026-12-12/ogren_izle_esik.json`). ADR-0024'te çok oturumlu öğrenmede
   (iki uçuşun ilk 20'şer s'si) üstünlük taşınmadı: üç kural da 0 yanlış alarm verdi ve ×1,5 eşiği CUSUM'dan duyarlı
   çıktı (0,0852 ↔ 0,0235; `benchmarks/dogrulama_2026-12-16/ogren_izle_cusum.json`). CUSUM isteğe bağlı kip olarak
   eklendi (`TINY_AERO_DEVICE_ALARM=cusum`); varsayılan ×1,5 eşiği değişmedi.
21. **Boşta kapısı ve çok sessiz makineler.** `learn` ve cihaz tabanı izlemesi boşta kapısının altındaki
    pencereleri atlar (ivme AC RMS < 0,0604 m/s² ve jiro AC RMS < 0,0205 rad/s). Titreşimi bu düzeyin altında
    kalan bir makinede öğrenme bitmez; `--ignore-idle-gate` ile öğrenilebilir ama bu durum doğrulanmadı.
22. **Güven kalibrasyonu çevrimdışı.** Sıcaklık CPU FP32 logitlerinden doğrulamada uyduruldu; çalışma zamanı
    kararları kalibrasyonsuz olasılıklarla doğrulandığı için T=1 kullanıyor. Gerçek O1'de TIDL INT8 çıktılarında
    (resmî betik, `test-seti/`) ECE 0,0640 → 0,0223 (CPU'dan uydurulan T ile); TIDL çıktılarında T ayrıca
    uydurulmadı (`benchmarks/o1_2026-12-11/resmi_calistir/ozet.json`).
23. **Arızalı motor konumu üründe yok.** Araştırmada şiddetler arası macro F1 0,42–0,70 (ort. 0,56); eşik 0,6
    altında. Sabit montaj gerektirir ve masa demosuna aktarılamaz.
24. **Uzaktan demo uyarımı fiziksel değil.** Uzaktaki karta dokunulamadığı için demo, IMU'nun öz-test
   uyarımını (ölçüm elemanını elektrostatik saptırma; kart hareket etmez) ya da etiketli yazılım enjeksiyonunu
   kullanır ([ADR-0013](adr/0013-remote-board-demo.md)). Bu, mekanik arıza tespitinin kanıtı değildir.
   Öz-test tepkisi gerçek O1'de ölçüldü ve güçlü: ivmede ~437–533 mg, jiroskopta 111–151 dps, gürültünün yüzlerce
   katı; TIDL + öz-test provasında cihaz anomalisi 0,60–0,92 s'de yakalandı, dinlenmede yanlış cihaz-anomalisi bölümü 0;
   sınıflandırıcı etiketi ise dinlenme pencerelerinin 105/530'unda `abnormal_vibration` idi
   (`benchmarks/o1_2026-12-11/oturum_olcumleri/selftest.json`, `rehearsal_ozet.json`). Uyarım yine de mekanik değildir
   ve sınıflandırıcının bu sırada verdiği etiket teşhis sayılmaz. Uzaktan demonun kurallara uygunluğu forumda
   (/t/1049) destekleniyor ama belgelerle çelişiyordu; forumdaki 2026-12-11 tarihli ek soru yanıtsız kaldı.
   Organizatörün katılımcı WhatsApp grubundaki duyurusu (2026-12-14), uzaktan erişimde fiziksel müdahale gerektiren
   sensör verisinin simülasyonla oluşturulabileceğini ve bunun belirtilmesinin yeterli olduğunu bildirdi; video buna
   göre çekildi (BLOCKERS B9). Duyurunun tarihli ekran görüntüsü henüz repoda yok. Video uzaktan erişim oturumunun
   ekran kaydıdır; kart fiziksel olarak görünmez. Teslim videosu v2'de (2026-12-18) uyarımın simüle olduğu ekranda,
   kanıt panelinde ("SİMÜLE uyarım") ve anlatımda belirtilir; anlatım ve altyazı sonradan eklendi, yalnızca sondaki
   sessiz kuyruk kırpıldı.
25. **Olay düzeyinde yanlış alarm ve gecikme takası.** Sağlam test uçuşlarında (117 s) varsayılan ayarla hâlâ 3 yanlış
   alarm bölümü var (eski ayarla 8). Kalıcılık artırıldığı için hafif hasarda (%5) tespit 4,7–4,9 s'ye uzadı.
   Eğitim/doğrulamada seçilen ayarın test gecikmesi seçim verisindekinden kötü (ortanca 2,74 s ↔ 0,80 s). Uçuşlar
   kısa olduğundan saat başı oranlar geniş belirsizlik taşır ([ADR-0015](adr/0015-event-level-evaluation.md),
   [ADR-0016](adr/0016-alarm-persistence.md)). Modelin görmediği uçuşlarda aynı kural çok daha fazla yanlış alarm
   veriyor: md. 30.
26. **Başka bir araca genelleme yok (dış doğrulama).** Hiç eğitim yapılmadan başka bir dört rotorlu araçta (DronePropA,
   QDrone 2, CC BY 4.0) sınıflandırıcı şans düzeyinde kaldı (pencere AUROC 0,475 / 0,481). Sağlam uçuşun çoğunu
   anomali saydı. Etiketsiz "öğren ve izle" katmanı da zayıf kaldı (AUROC 0,58–0,59). Yeni bir platform için o
   platformdan veriyle uyarlama gerekir ([ADR-0018](adr/0018-external-validation-dronepropa.md)). **Çekince:** bu
   deneyde DronePropA'nın 1 kHz sinyali yalnızca kenar örtüşmesi süzgeciyle 375 Hz'e indirildi; eğitim verisindeki
   uçuş kontrolcüsü süzgeci (ivme 20 Hz, jiroskop 46 Hz; md. 8) ya da kartın DLPF'si uygulanmadı. Model eğitim ve
   dağıtım zincirine değil, filtresiz 1 kHz zincire bakıyordu. **Zinciri eşlenmiş tekrar (ADR-0019, SP2 onay seti
   ve SP1) bu çekinceyi kapattı:** girdi genliği eşlendiğinde (ivme AC RMS oranı 0,78–0,90 ×) sınıflandırıcı AUROC'u
   0,449 (SP2 IMU 1), tüm varyantlarda ≤ 0,60; "platform sınırı" yargısı korunuyor. Öğren ve izle SP2'de 0,74–0,90,
   SP1'de 0,58–0,66 verdi; arıza/oturum karışıklığı dışlanamadığı için bu, aktarılabilirliğin kanıtı değildir ve sabit
   eşikte arıza yakalama düşüktür (≤ %29) ([ADR-0019](adr/0019-external-validation-matched-chain.md),
   `benchmarks/dis_dogrulama_dronepropa_v2.json`). Kendi aracımızda (UAV-FD) görülmemiş motorda ise katman sınıflandırıcıyı ön kayıtlı kurala göre geçmedi: md. 34.
27. **Test başlığı tek motora dayanıyor ve iyimser (LOMO).** Test bölmesinde tek bir görülmemiş motor (M4) var.
   Test verisine dokunmadan yapılan bir-motor-dışarıda çapraz doğrulamada (ADR-0020 (a), 5 kat, tohum 1) gerçek veri
   F1'i resmî tanımla ortanca 0,5624 (0,3742–0,7440), 2 sınıf görünümüyle ortanca 0,7399 (0,4807–0,8437); havuzlanmış
   OOF resmî tanımla 0,4585 [0,4466–0,6959]. Tohum 2 ve 3 sonradan koşuldu (ADR-0022 (B)): tohum ortalamalarının
   ortancası 2 sınıf görünümüyle 0,7327 (0,5059–0,8647), resmî tanımla 0,5765. Tek katta tohumlar arası fark 2 sınıf
   görünümünde en çok 0,1249 (M2), resmî tanımla en çok 0,312 (M2: 0,3742 / 0,6509 / 0,6862)
   (`benchmarks/dogrulama_2026-12-14/lomo_cnn_tohum_1_3.json`). Test değeri 0,9249 her tohumda aralığın üstünde: test motoru elverişli, 0,925
   beklenen genellemeyi iyimser gösterir. Uçuştan uçuşa değişkenlik motordan motora değişkenlik kadar büyük
   (NO_FAULT1 iki katta da ~%45 doğru). Ön kayıtlı üç iyileştirme denemesi (ADR-0021: AdaBN, uçuş düzeyi artırım, mixup) bu aralığı
   yükseltmedi (2 sınıf ortanca 0,3189 / 0,7342 / 0,7329; hepsi olumsuz). Testteki pencere düzeyi bootstrap aralıkları (gerçek veri F1 [0,8937–0,9529])
   bağımlı pencereleri bağımsız saydığı için dardır (`benchmarks/dogrulama_2026-12-12/lomo_cv.json`,
   `guven_araliklari.json`).
28. **Gerçek O1'de yoklamalı okuma zaman boşlukları üretiyor.** 15 dakikalık TIDL testinde (kart hareketsiz) etkin
   örnekleme hızı 372,0 Hz (beklenen 375, ~%0,8 örnek kaçtı) ve pencerelerin **%2,4'ü (255) `timestamp_gap`** ile
   geçersiz sayıldı; 54 kısa SENSOR_INVALID bölümü (her biri ~4 pencere, aralar 2,7–55 s). Ölçüm varsayılan `poll` kipiyle yapıldı: sürücü
   sensörü donanım FIFO'su olmadan zamanlayıcıyla yokluyor; Linux süreci kısa süre beklettiğinde örnek kaçıyor. Güvenlik mantığı
   tasarlandığı gibi çalıştı (alarm yerine "sensör verisi geçersiz", yanlış anomali alarmı 0), ama bu sürelerde izleme
   kör kalır. Kart dışındaki uzun süreli akış testi (ARM64, 3 × 20 dk) sentetik kaynakla yapıldığı için bu kayıp orada
   görülemezdi (`benchmarks/o1_2026-12-11/dayaniklilik_15dk/`). Düzeltme olan ICM-20948 donanım FIFO okuma kipi
   (`--imu-read-mode fifo` / `TINY_AERO_IMU_READ_MODE`) 2026-12-14'te aynı koşulda kartta denendi: 240 s'de 2812
   pencere, geçersiz pencere 0, etkin hız 376,6 Hz, yanlış alarm 0 (`benchmarks/o1_2026-12-14/dayaniklilik_fifo/`).
   Sınırlar: FIFO testi 15 dk değil 240 s sürdü (2026-12-18'de 30 dk FIFO dinlenme koşusu: 0 / 21.093 geçersiz pencere);
   FIFO isteğe bağlı kaldı (2026-12-18'de bir gün varsayılandı, ADR-0034 KALDI ile geri alındı); FIFO + öz-test
   uyarımı kartta iki demo çekiminde çalıştırıldı: 2026-12-14'te 609 pencerede geçersiz 0 (aynı gün `poll`
   kipli ilk çekimde 236; `benchmarks/o1_2026-12-14/demo_cekim/take_193452.txt`, `take_183342.txt`), 2026-12-18'de
   562 pencerede geçersiz 0 (`benchmarks/o1_2026-12-18/demo_cekim/take_171352.txt`). Teslim videosu v2 bu 2026-12-18
   FIFO çekimidir, önceki video 2026-12-14 FIFO çekimiydi; ikisi de kısa çekimdir (2026-12-18 günlüğü 48 s) ([SENSOR_INTEGRATION.md](SENSOR_INTEGRATION.md) §3b). 2026-12-17'de yoklama kipi bir
   kez daha uzun koşuldu: 45,9 dk dinlenme öğren-izle koşusunda 31.640 pencerenin 1.269'u (%4,0) geçersiz, 318
   `SENSOR_INVALID` olayı (sürücü: kayıp 20.246, geç 20.019, yinelenen 66.431) ve ADR-0029 kapısı aynı nedenle K3'te
   KALDI (`benchmarks/o1_2026-12-17/OZET.md`). Bunun üzerine 2026-12-18'de varsayılan `fifo` yapıldı (ADR-0034), ama
   ön kayıtlı kart kabul protokolü aynı gün 1 FIFO tampon sıfırlaması yüzünden KALDI ve varsayılan `poll`'a geri
   alındı; FIFO isteğe bağlıdır (md. 7). Yani bu madde varsayılan kip için açıktır.
29. **Bu küçük modelde TIDL CPU'dan hızlı değil ve canlı hatta CPU'yu boşaltmıyor.** Gerçek O1'de model tek başına TIDL ile
   1,37 ms, Cortex-A53 CPU ile 1,06 ms (2000 tekrar); 30 s canlı izlemede süreç TIDL ile tek çekirdeğin %44,1'ini, CPU
   arka ucuyla %40,9'unu kullandı (model yükleme ve başlangıç dahil). TIDL'e veri aktarma ve çağrı maliyeti ≈24 bin parametrelik (ONNX) modelin hesabından
   büyük; yükün çoğu sensör okuma ve izleme katmanlarından geliyor (tüm hat pencere başına 13,3 ms, çıkarım 1,7 ms).
   2026-12-14'teki `tidl_perf.py` ölçümünde (model tek başına) boşta p50 TIDL 1,201 ↔ CPU 0,887 ms;
   çekirdekler meşgulken p99 TIDL 1,564 ↔ CPU 6,242 ms ve çağrı başına süreç CPU'su 0,728 ↔ 1,111 ms (boşta 0,856 ↔
   0,911 ms) TIDL'de düşük (`benchmarks/o1_2026-12-14/OZET.md`). Bu, model çağrısı düzeyindedir (yalıtılmış ölçüm); yukarıdaki
   canlı hat ölçümünde süreç CPU'su TIDL ile düşmedi. Yük altındaki yalıtılmış üstünlük 2026-12-15 ölçekleme
   oturumunun jüri modeli satırında da görüldü (yani iki oturum; p99 1,5430 ↔ 5,5973 ms; `benchmarks/o1_2026-12-15/tidl_olcekleme/OZET.md`),
   ama 2026-12-17 canlı hat ölçümünde (ADR-0031, yük altında varsayılan hücre) çıkarım p99 TIDL 3,61 ↔ CPU 2,44 ms ve
   toplam süreç CPU payı %29,5 ↔ %29,6 çıktı (`benchmarks/o1_2026-12-17/rt_yuk/OZET.md`).
   TIDL, yarışmanın hızlandırıcı kullanımı koşulu için kullanılır; genel hız ya da CPU kazancı iddia edilmez
   (`benchmarks/o1_2026-12-11/oturum_olcumleri/benchmark_*.txt`, `cpu_kullanimi.json`). Daha büyük modellerde TIDL'in
   kazancı yalnızca eğitilmemiş gecikme sondalarıyla ölçüldü; daha büyük, eğitilmiş bir model için ölçeklenebilirlik
   iddiası yoktur. Ölçüm ön kayıtlı bir ölçekleme çalışmasıdır (ADR-0025: eğitilmemiş gecikme sondaları, genişlik ×1/×2/×4/×8 × statik batch
   1/8/32). 12 sondanın 12'si x86'da derlendi (1 alt-graf, 11/11 düğüm C7x'te, derleyici raporu;
   `benchmarks/tidl_olcekleme/`) ve 2026-12-15'te O1'de tek oturumda ölçüldü (`benchmarks/o1_2026-12-15/tidl_olcekleme/`).
   Sonuç bu maddeyi açıklıyor, değiştirmiyor: TIDL çağrı başına ~1 ms'de neredeyse sabit, CPU MAC ile büyüyor; batch
   1'de TIDL ancak ×2 genişlikte (1,61 MMAC/pencere; 0,94 ↔ 1,32 ms p50) CPU'yu geçiyor. **Jüri modeli (0,94 MMAC)
   bunun altında; aynı oturumda batch 1'de TIDL 1,16 ↔ CPU 0,87 ms.** Batch 8/32 ile TIDL her genişlikte pencere başına
   kazanıyor, ama batch 32 TIDL çıktıları CPU ile tutmuyor (argmax uyumu 0,50–0,75, bir sıra kaydırma farkı en çok
   0,80); batch 32 sayıları yalnızca hız sondasıdır, kullanılabilir hız olarak sunulmaz. Sondalar eğitilmemiştir,
   doğruluk iddiası yoktur. Eğitilmiş ×2 / ×4 adaylar (ADR-0026) ön kayıtlı INT8 uyum kuralını geçmedi (md. 32); jüri
   modeli büyütülmedi. Jüri modelinin `subgraph_0_tidl_net.bin` dosyası
   yeniden derlemeyle SHA256 düzeyinde yeniden üretilemiyor (TIDL derleyicisi aynı girdiyle farklı bayt üretiyor).
   Bu çözülmedi; ama dağıtılan artefaktların baytları her resmî koşudan sonra denetlenebilir:
   `scripts/sonuc_karsilastir.py` (ADR-0032) ONNX ve dört TIDL dosyasının SHA256'sını sabit değerlerle, koşunun
   tahminlerini commit'li O1 çıktısıyla dosya dosya karşılaştırır.
30. **Alarm kuralı modelin görmediği uçuşlarda çok yanlış alarm veriyor (OOF).** ADR-0016'nın (6, 3) kuralı LOMO
   modelleriyle katlar dışında (ADR-0020 (c), 3,44 dk sağlam akış) 29 yanlış alarm bölümü verdi (saatte 506; sayım %95
   [19,42–41,65]); seçim verisinde 0'dı. Bu, ADR-0016 seçim yanlılığının doğrudan ölçüsüdür. 58 adaydan hiçbiri sıfır
   bölüm bütçesini sağlamadı; ön kayıt gereği varsayılan değişmedi. Kanıt biriktiren EWMA/CUSUM ailesi daha iyi bir
   takas gösterdi (ör. EWMA λ 0,1: 3 bölüm, ortanca 0,54 s), ama bu yalnızca 3,44 dakikaya ve tek tohuma dayanır
   (`benchmarks/dogrulama_2026-12-12/alarm_oof_secim.json`). Üç tohumlu ön kayıtlı tekrarda (ADR-0024; aynı ızgara,
   havuzlanmış 10,31 dk, bütçe 1 bölüm) **58 adaydan hiçbiri üç kısıtı birlikte sağlamadı;** kural geçmedi, varsayılan
   (6, 3) kaldı ve test çalıştırılmadı. Mevcut (6, 3) havuzlanmış 75 bölüm verdi; ADR-0015 tanımıyla 30/30 tespit
   edenler içinde en az yanlış alarm veren EWMA λ = 0,2, c = −1 18 bölüm verdi (saatte 104,7 [62,1–165,6]), yani hâlâ
   bütçenin çok üstünde. O 30/30'un 14'ü eklenmeden önce zaten süren bir yanlış alarmdır; yeni alarmla tespit 16/30
   (`benchmarks/dogrulama_2026-12-16/alarm_kanit_oof.json`). EWMA / CUSUM kipleri çalışma zamanına isteğe bağlı
   olarak eklendi (`TINY_AERO_ALARM_MODE`); doğrulama iddiası taşımaz ve kartta çalıştırılmadı. Üç tohum aynı uçuşları
   kullandığı için havuzlanmış dakikalar bağımsız değildir ve aralıklar iyimserdir.
31. **Tohum değişkenliği yalnızca başlatma değişkenliğidir; LOMO sınıflandırma, OOF alarm seçimi ve LOMO şiddet üç tohumla ölçüldü (ADR-0020, ADR-0022, ADR-0024, ADR-0033).** Ön kayıt LOMO, OOF alarm ve
   LOMO şiddet için 3 tohum istiyordu; makine paylaşıldığı için bütçe kuralı gereği ADR-0020 kapsamında yalnızca
   tohum 1 koştu. LOMO sınıflandırma için tohum 2 ve 3 sonradan koşuldu (ADR-0022 (B)): 2 sınıf görünümünde tohum
   başına ortanca 0,7399 / 0,6846 / 0,7447, tohum ortalamalarının ortancası 0,7327; tek katta tohumlar arası fark en
   çok 0,1249 (M2). Resmî tanımla tohum ortalamalarının ortancası 0,5765 ve tek katta fark en çok 0,312 (M2: tohum 1
   0,3742, tohum 2 0,6509, tohum 3 0,6862); resmî tanımda tohum değişkenliği daha büyüktür
   (`benchmarks/dogrulama_2026-12-14/lomo_cnn_tohum_1_3.json`). OOF alarm seçimi ADR-0024 ile üç tohumla
   tekrarlandı (md. 30). LOMO şiddet analizi de 2026-12-16'da üç tohumla koşuldu (ADR-0033): tohum 2–3 daha önce
   koşulmamıştı, çünkü `training/severity_controls.py` kontrol noktasını her tohum için tohum 1 klasöründe arıyor ve
   bulamayınca **sessizce** atlıyordu (düzeltildi; eksik kontrol noktası artık hata verir). Tohum 1 commit'li
   değerleri birebir yeniden üretti. Kat ortalamaları ± SS: M1 0,3308 ± 0,0063, M2 0,4983 ± 0,0138, M3 0,8416 ±
   0,0128, M5 0,6463 ± 0,0619, M6 0,5524 ± 0,0703; tohum ortancaları 0,5724 / 0,5140 / 0,6106; tohum ortalamalarının
   ortancası **0,5524** → ön kayıtlı K1 (tek tohum yorumu korunur, test 0,802 iyimser). Tohumlar arası en büyük kat
   aralığı 0,1363 (M6), katlar arası farktan çok küçük
   (`benchmarks/dogrulama_2026-12-16/siddet_lomo_3tohum/`). Üç tohum yalnızca başlatma değişkenliğini ölçer; her
   motor için tek bir %5 ve tek bir %10 uçuşu olduğundan uçuştan uçuşa değişkenlik örneklenmez.
32. **Geniş modeller INT8'e daha duyarlı; hızlandırıcıyı haklı çıkaran model yok (ADR-0026, ADR-0028).** Jüri tarifiyle eğitilen
   ×2 (E09w2, 32-64-128) ve ×4 (E09w4, 64-128-256) genişlikli adaylar doğrulamada daha doğru (val macro F1 3 tohum
   ort. 0,9293 / 0,9314 ↔ E08yfw 0,9186; flip180x ve rot_random eşiklerin üstünde), ama x86 INT8 TIDL emülasyonunda
   FP32 argmax'ıyla uyumları 0,9574 / 0,9767, ön kayıtlı eşik 0,99'un altında (jüri modeli aynı denetimde 0,9922);
   derleme tam (1 alt-graf, 11/11 düğüm C7x). Uyumsuzluklar normal ↔ anormal titreşim arasında. Nedeni ayrıştırılmadı
   (ADR-0026'da kalibrasyon, katman başına nicemleme, 16 bit denenmedi; ön kayıt derleme ayarlarını sabitledi). Sonuç olumsuz:
   isteğe bağlı model eklenmedi, jüri modeli değişmedi. Test verisi kullanılmadı, LOMO (B) koşulmadı, kartta ölçülmedi;
   kart betiği (`scripts/board_wide_model_check.sh`) yalnızca bilgi amaçlıdır ve sonucu değiştiremez
   (`benchmarks/dogrulama_2026-12-16/genis_model/`). Bu sonuç görüldükten sonra tasarlanan ön kayıtlı takip
   (ADR-0028, `benchmarks/dogrulama_2026-12-16/genis_model_kalibrasyon/`) aynı adaylarda sabit 6 hücreli bir TIDL
   kalibrasyon ızgarası denedi (daha çok kalibrasyon karesi ve yanlılık kalibrasyonu yinelemesi, kanal başına ağırlık,
   karma ve tam 16 bit): hiçbir hücre `val_emul_258`'de 0,99'a ulaşmadı, en iyisi yine ADR-0026 ayarı (0,9574 /
   0,9767), tam 16 bit bile 0,9070 / 0,9264. Kanal başına seçenek emüle çıktıyı değiştirmedi; G1–G5 kalibrasyon
   kümesini, kare ve yineleme sayısını birlikte değiştirdiği için düşüşün nedeni ayrılamadı. Jüri modelinin kendi
   uyumu aynı emülasyonda S1'de 0,9922, ayrık S2'de 0,9882'dir; 0,99 eşiği jüri modelinin düzeyindedir ve S2 S1'den
   yalnızca indeks düzeyinde ayrıktır.
33. **Yük altında uçtan uca gerçek zamanlılık: 2026-12-16 kararı EKSİK, 2026-12-17 yeniden koşusu GEÇTİ; tek koşu; RT isteğe bağlıdır (ADR-0031).** Bunun için `live`'a isteğe bağlı çekirdek sabitleme ve
   `SCHED_FIFO` (`--cpu-affinity`, `--rt-priority`), pencere gecikmesi istatistikleri (`--latency-stats`) ve kaynak
   kaydı (`--resource-interval`) eklendi; ön kayıtlı kart matrisi ({boşta, yük} × {tidl, cpu} × {varsayılan, sabit +
   RT 50}, FIFO kipi, hücre başına 120 s; R1–R4 kuralı, karar GEÇTİ / KALDI / EKSİK) 2026-12-16'da O1'de koşuldu
   (`benchmarks/o1_2026-12-16/rt_yuk/`) ve karar **EKSİK**: TIDL'de R1–R4 geçti (yük altında RT ile pencere gecikmesi
   p99 11,62 ↔ varsayılan 28,60 ms, uçtan uca p99 33,58 ↔ 49,43 ms), CPU'da R1–R3 geçti, ama gerekli
   `yuk_cpu_varsayilan` hücresi geçersizdi; ön kayıtlı karar iki arka ucu istediği için sonuç yoktur ve yeniden koşu
   gerekir. O hücrede IMU baştan nominalin ≈ 2 katı çerçeve verdi (752,4 Hz), sürücünün zaman çizelgesi ana makine
   saatinin ilerisine kaydı ve uçtan uca gecikme negatif çıktı; sürücü o koşuda hata vermedi (donanım nedeni
   belirlenemedi). 2026-12-17'de sürücüye çerçeve hızı denetimi eklendi (`rate_faults`, FIFO sıfırlaması,
   algılamadan sonraki veri karantinada geçersiz, 3 ardışık arızada ya da 600 s içinde 3 öncü arızasında
   `SensorError`; sürekli 2× hızda koşu sıfırlamasız simülatörde ≈ 4,6 s'de, 60–150 ms'lik duraklamalarla
   ~0,2–1 s'de bir taşma sıfırlaması gelen simülatörde 4,9–12,5 s'de durur; [SENSOR_INTEGRATION.md](SENSOR_INTEGRATION.md) §6d);
   yalnızca simülatörde doğrulandı, kartta yeniden koşu gerekir (2026-12-18 ek: düzeltme 2026-12-17 yeniden koşusunda kartta çalıştı (`52240e5`); sekiz hücrenin hepsinde `rate_faults` 0, yani algılama kartta tetiklenmedi ve kartta doğrulanmadı; `benchmarks/o1_2026-12-17/rt_yuk/karar.json`). Denetimin sınırları: (i) ilk algılamadan önceki
   veri (sıfırlamasız ≈ 0,5 s'lik öncü, 375 Hz'de ≈ 11 pencere; sık sıfırlamada 0,55–1,8 s, 4–13 pencere) sonradan
   geçersiz sayılmaz; (ii) ≈ 0,5 s'den kısa bir 2× geçici
   hiç algılanmaz; (iii) kalıcı ılımlı fazlalıkta etkin eşik 1,25 oranı değil öncü sınırıdır: boşaltma 8'de
   ≈ +%6, boşaltma 12'de ≈ +%4 üstü (bu eşik sıfırlamalar seyrekken geçerli; sık FIFO taşma sıfırlamasında geri adım öncüyü sildiği için etkin eşik 1,25 oranıdır: simülatörde +%20 hızlı yonga, ≈ 0,2 s'de bir 60–150 ms duraklamayla 60 s arızasız kaldı; simülatörde boşaltma 12: +%4 300 s arızasız, +%5 üç öncü arızasıyla
   `SensorError`; yük altında daha büyük boşaltmalarda daha da altı) arıza verir; (iv) arıza
   sonrası geri adım zaman damgalarını bilerek geriye götürür, `StreamWindower` ve CSV oynatma örtüşen örnekleri
   sessizce atar (örtüşen ve dikişteki çerçeveler geçersiz işaretli olduğundan geçerli pencereye girmezler); (v)
   ≈ +%6'dan hızlı bir yongada sıradan bir FIFO sıfırlaması da geri adım atar, yani eski davranışla birebir
   aynılık yalnızca nominal ve ≈ +%5'e (boşaltma 8) / ≈ +%4'e (boşaltma 12) kadar hızlı yongalar için geçerlidir. Karar (EKSİK) değişmez. Ön kayıtlı geçerlilik denetimleri (G1–G6) örnek hızına bakmıyor; bu
   hücreyi yalnızca yük süresi denetimi dolaylı yakaladı. Boşta RT hücrelerinde birer koşu ortası FIFO sıfırlaması
   vardı (R1 yalnızca yük + RT hücrelerine uygulanır). Kart dışında yalnızca ARM64 Ubuntu 22.04
   konteynerinde, simüle IMU ile kuru çalıştırma yapıldı: sabitleme ve `SCHED_FIFO` Linux ARM64'te uygulanıyor, CPU
   hücreleri geçerli; TIDL hücreleri kart dışında koşamadığından kuru karar beklendiği gibi EKSİK'tir ve bu koşunun
   gecikme sayıları kart sonucu değildir. Sınırlar: (a) RT ve sabitleme varsayılan değildir ve sonuç ne olursa olsun
   varsayılan olmaz (root ya da `CAP_SYS_NICE` ister, sistemin geri kalanını aç bırakabilir; ayrı ADR gerekir); izin
   yoksa koşu durmaz, uygulanmadığı kaydedilir. (b) Matristeki yük çıkarım çekirdeğini boş bırakır; varsayılan
   zamanlayıcı canlı süreci büyük olasılıkla zaten o çekirdeğe taşır. Bu yüzden R4 RT'nin **zarar vermediğini** sınar
   (do-no-harm), kazancını değil; yükün tüm çekirdekleri kapsadığı ağır senaryo bu matriste yoktur. (c) Tek koşu, tek
   kart, sabit hücre sırası (ısınma / frekans etkisi karışabilir); p99 hücre başına ≈ 1400 pencereden hesaplanır.
   (d) PREEMPT_RT çekirdekte SPI dahil kesme iş parçacıkları da `SCHED_FIFO 50`'dedir; yorum çekirdeğin kesme modeline
   bağlıdır (`ortam.txt` bunu kaydeder). **Yeniden koşu (2026-12-17, `benchmarks/o1_2026-12-17/rt_yuk/`): GEÇTİ.**
   Aynı betik, matris ve kural, kod `52240e5` (çerçeve hızı denetimi dahil): 8/8 hücre geçerli, iki arka uçta R1–R4
   geçti; yükte pencere p99 tidl 16,78 → 11,66 ms, cpu 14,64 → 11,14 ms; bütün hücrelerde geçersiz pencere, FIFO
   sıfırlaması ve `rate_faults` 0. Bu yeni bir koşudur; 2026-12-16 kararı (EKSİK) değişmez. Yukarıdaki (a)–(d) sınırları
   aynen geçerlidir; özellikle R4 kazancı değil zarar vermemeyi sınar, sonuç tek koşu ve tek karttır ve 2026-12-16'daki
   ≈ 2 kat çerçeve hızının nedeni bilinmiyor (bu koşuda görülmedi).
34. **"Öğren ve izle" katmanı, sınıflandırıcının zayıf genellediği görülmemiş motorda yardımcı olmadı (ADR-0035, LOMO, ön kayıt: DESTEKLENMEDİ).**
   Her LOMO katında eşli sağlam uçuşun ilk 20 s'sinden cihaz tabanı öğrenildi (ADR-0009 ayarları, `bands`), kalanı o
   motorun arızalı uçuşlarıyla karşılaştırıldı; test verisi kullanılmadı. Eşikten bağımsız pencere AUROC'u yüksek
   (ortalama 0,9832, 0,9615–0,9999), ama aynı taban başka sağlam uçuşları da öğrenilen uçuşun kalanından iyi ayırıyor
   (ortalama 0,8576). M1/M6/M2'de (AUROC_ctrl 0,9457 / 0,9457 / 0,9604) skor büyük ölçüde uçuş kimliğini yansıtıyor;
   M3/M5'te AUROC_ctrl 0,7170 / 0,7194, başka sağlam ↔ arızalı AUROC 0,9706 / 0,8624, yani arızaya özgü bir bileşen
   var. Ön kayıtlı fark koşulu bilgi olarak tuttu (ortalama AUROC − AUROC_ctrl 0,1256 ≥ 0,10), ama niteleyici yalnızca
   DESTEKLENDİ durumunda uygulanır. Tabanın
   kendi eşiğinde (×1,5) öğrenilen uçuşun kalanında yanlış alarm yok, ama hafif arızalarda yakalama çok düşük
   (pencere düzeyinde M5 %3, M1 %10, M6 %15). Dengeli tespit CNN'i (aynı motor olmadan eğitilmiş, 3 tohum) yalnızca 2/5
   katta geçti (M1 0,5516 ↔ 0,5492, M2 0,8819 ↔ 0,7219); M3, M5, M6'da CNN daha iyi (0,8996 / 0,8007 / 0,7003 ↔
   0,8395 / 0,5153 / 0,5746). Ön kayıtlı kural 4/5 istiyordu. Sınırlar: her motor için tek %5 ve tek %10 uçuşu;
   M1 ve M6 aynı sağlam uçuşu paylaşıyor; taban ve CNN aynı uçuşların farklı pencere kümelerinde ölçüldü
   ([ADR-0035](adr/0035-learn-monitor-unseen-motor.md), `benchmarks/dogrulama_2026-12-18/ogren_izle_lomo/`).
