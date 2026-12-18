# T3-GEM-O1 Uzaktan Erişim Oturumu ve Topluluk Notları

Bu belge, T3 Gemstone O1 (`T3-GEM-O1`) uzaktan erişim kartında gerçek ölçüm, profil ve demo sürecinde karşılaşılan durumları, çözümlerini ve T3 Gemstone Forum'a katkı olarak paylaşılabilecek pratik notları kaydeder.

> **Gizlilik notu:** Bu dosyada uzaktan erişim IP adresi, port, kullanıcı adı, parola veya SSH anahtarı gibi hiçbir özel bilgi yer almaz.

## 1. Uzaktan erişim kartında ilk kurulum (Edge AI + Overlay)

- **Gözlem:** Uzaktan erişim kartları (`T3 Gemstone O1 Obsidian`, `aarch64`, çekirdek `6.12.24-ti`) oturum başında `t3-gem-o1-edgeai` paketi ve TIDL overlay'i (`/opt/t3-edgeai-env`, `k3-am67a-t3-gem-o1-edgeai-apps.dtbo`) **kurulu olmadan** gelir.
- **Çözüm (resmî forum onayı + şartname s.4):**
  1. `sudo apt update && sudo apt install -y t3-gem-o1-edgeai git`
  2. `/boot/uEnv.txt` içindeki `overlays=` satırının sonuna `k3-am67a-t3-gem-o1-edgeai-apps.dtbo` eklenir.
  3. `sudo reboot` ile kart yeniden başlatılır (forumda açıkça serbest olduğu teyit edilmiştir).
- **Süre notu:** Kurulum 260+ bağımlılık paketi indirdiği ve açtığı için ilk oturumun başında ~7–10 dakika ayırmak gerekir.

## 2. Home dizini yedekleme ve `sudo su` tuzağı

- **Gözlem:** Uzaktan erişim sisteminde oturum sonunda yalnızca normal kullanıcının `/home/<kullanici>` dizini yedeklenir (kota: 2048 MB); `/root` ve sistem paketleri sıfırlanır.
- **Sorun riski:** `sudo su` sonrası `cd ~` yapılırsa çalışma `/root` altına gider ve oturum bitiminde tüm dosyalar/çıktılar silinir.
- **Çözüm:**
  - Repo ve çıktılar normal kullanıcı olarak `~` (`/home/<kullanici>/challenge-01`) altında tutulur.
  - Root yetkisi gerektiğinde `cd ~` yapmadan `sudo -s` (bulunulan dizini korur) + `source /opt/t3-edgeai-env` kullanılır.
  - Ek Python paketleri kurulurken kota dostu olması için `pip install --no-cache-dir` tercih edilir.
  - Oturum bitiminden 10–15 dk önce (son 5 dk erişim kesilir) `du -sh ~` ile kota kontrol edilir ve çıktılar `scp` ile yerel bilgisayara yedeklenir.

## 3. Kritik bulgu: TIDL `netVersion` uyumsuzluğu (`11_00_08_00` vs `11_00_06_00`)

- **Belirti:** Kartta `TIDLExecutionProvider` aktif ve `/opt/model_zoo` modelleri sorunsuz çalışırken, `edgeai-tidl-tools 11_00_08_00` ile derlenen kendi modelimiz şu hatayla CPU'ya düştü:
  `[ONNXRuntimeError] : 1 : FAIL : Create state function failed. Return value:-1`
- **Kök neden tespiti (`/opt/vx_app_arm_remote_log.out`):**
  ```text
  [C7x_1 ] VX_ZONE_ERROR: [tivxKernelTIDLCreate:964] Network version - 0x20250630, Expected version - 0x20250429
  ```
  Karttaki referans paketler (`t3-gem-o1-edgeai 11.0-3`, `arm-tidl-j722s 11.0.0-2`, `t3-edgeai-firmware 11.0.1`) **`0x20250429`** ağ sürümünü beklerken, `edgeai-tidl-tools 11_00_08_00` **`0x20250630`** üretmektedir.
- **Çözüm:** Derleme aracını **`11_00_06_00`** etiketine çekip (`training/tidl_kurulum.sh` varsayılanı güncellendi) `b16` ve `int8` derleme çıktılarını yeniden ürettik.
- **Ek bulgu (`11_00_06_00` ONNX içe aktarıcı hatası):** `11_00_06_00` içindeki topolojik sıralama (`tidl_onnxRtImport_EP.cpp:1430`), iki girişi aynı tensör olan `Mul(x, x)` düğümünde `"Could not open sort onnx graph in topological order"` hatasıyla çöküyor (`11_00_08_00`'de düzeltilmişti). `training/tidl_uyumlu.py` içine `oz_carpimi_ayir()` eklendi: `Mul(x, x)` yerine sıfır parametreli, matematiksel olarak birebir eşdeğer `AveragePool(1×1, stride=1)` ile `Mul(x, AvgPool1x1(x))` kullanıldı (CPU ile en büyük göreli fark `3.91e-07`, tüm **22/22 düğüm** tek alt grafikte C7x+MMA'da).
- **Docker ile derleme notu:** `edgeai-tidl-tools` PC emülatörü `/dev/shm` üzerinden paylaşımlı bellek kullandığından varsayılan 64 MB Docker `/dev/shm` ile `SIGBUS` (`-7`) verir; `--shm-size=1g` ve `graphviz` (`libgvc6`/`libcgraph6`) paketi gereklidir.
- **Forum katkısı notu:** Kartta TIDL `Return value:-1` alan diğer takımlar, `sudo timeout 2 /opt/vx_app_arm_remote_log.out` komutuyla C7x çekirdeğinin gerçek hata mesajını (özellikle `Network version` satırını) anında görebilir ve `11_00_06_00` kullanarak sorunu çözebilir.

## 4. Gerçek donanım bulgusu: Tam 16-bit (`b16`) C7x_1 DSP istisnası ve INT8 başarısı

- **Belirti:** `11_00_06_00` (`0x20250429`) ile derlenen `artifacts/b16` (16-bit) oturumu `TIDLExecutionProvider` ile başarıyla açtı (`874 ms`), ancak ilk çıkarımda C7x_1 DSP donanım istisnası (register dump) vererek kilitlendi. Kart `sudo reboot` ile temizlenip yeniden açıldı.
- **Çözüm ve sonuç:** Aynı modelin `11_00_06_00` ile derlenen **`artifacts/int8`** sürümü gerçek `T3 Gemstone O1 Obsidian` üzerinde **22/22 düğümle** tek alt grafikte hatasız çalıştı:
  - Resmî değerlendirme (`olcum/calistir.py`, 117 test görüntüsü, internetsiz): **AUROC 0,9926**, AP **0,9973**, F1 **0,9591**, precision **1,000** (0/28 yanlış alarm), recall **0,9213**, **3,31 FPS** (`302,35 ms` ort / `302,66 ms` p95), ARM CPU **%7,7**, RAM tepe **286,9 MB**, SoC sıcaklığı **40,6 °C**.
  - Performans profili (`src/profil.py`, `docs/profil.md`): TIDL INT8 (`298,20 ms`, CPU %3) vs ARM A53 CPU FP32 (`5886,39 ms`, CPU %397) → **19,7× hızlanma**, **132× daha az CPU yükü**, sıfır AUROC kaybı (`0,9926` vs `0,9916`).
- **Oturum kota kontrolü:** Tüm kurulum, test ve profil sonrası `du -sh ~` = **166 MB / 2048 MB** (kota fazlasıyla güvende).

## 5. C7x katman döngü profili ile 4,2× ek hızlanma (`3,31 FPS → 13,25 FPS`)

- **Teşhis (`debug_level=1` C7x donanım döngü sayaçları):**
  - Toplam C7x döngüsü: `294.362.734` (`294,4 ms`)
  - **Katman 23 (`AveragePool 1×1, stride=1`):** **`227.191.599` döngü (`227,2 ms` — toplam sürenin %77,2'si!)**
  - Geri kalan 25 katmanın tamamı (Öğretmen + Öğrenci PDN-S + Fark + Mul + Ortalama): yalnızca **`67.171.135` döngü (`67,2 ms`)**.
  - Nedeni: TIDL'in `AveragePool` çekirdeği `1×1` boyutu için `384×56×56` tensörde vektörize olmayan skaler yola düşmektedir.
- **Mimari çözüm (`training/tidl_uyumlu.py`):** `AveragePool(1×1)` yerine, hemen önündeki `Add(parca0, parca1)` düğümünün vektörize C7x çekirdeğinde çalışan eşdeğer `Add(parca1, parca0)` kopyası kullanıldı (sıfır ek ağırlık, birebir aynı matematiksel çıktı, CPU ile en büyük göreli fark `3,88e-07`, **22/22 düğüm** C7x+MMA'da).
- **Gerçek T3-GEM-O1 ölçümü (iyileştirme sonrası):**
  - Katman 23: `227,2 ms` → **`0,177 ms`** (**1.286× katman hızlanması**).
  - Toplam C7x döngüsü: `294,4 ms` → **`67,56 ms`**.
  - Resmî `olcum/calistir.py` (117 test görüntüsü, internetsiz): **AUROC `0,9926`**, AP `0,9973`, F1 `0,9591` (precision `1,000`, 0/28 yanlış alarm), **uçtan uca `13,25 FPS`** (`75,47 ms` ort / `75,80 ms` p95), **yalnız model `14,02 FPS`** (`71,34 ms` ort / `71,48 ms` p95), RAM tepe `286,8 MB`, SoC `43,2 °C`.
  - Aynı karttaki ARM A53 CPU FP32 tabanına (`5886,39 ms`, `0,2 FPS`) kıyasla **82,5× model hızlanması**.
- **Sızıntısız INT8 eşik doğrulaması:** 280 sağlam eğitim+doğrulama görüntüsü INT8 modeliyle kartta 25,4 saniyede ölçüldü (`docs/esik_skorlari_int8.csv`: `p99 = 0,343`, `maks = 0,760`). Test setine göre kural değiştirmemek için FP32 doğrulama eşiği (`0,710`) korundu.
- **Topluluk önerisi:** T3-GEM-O1'de beklenenden düşük FPS alan takımlar, `TIDLExecutionProvider` seçeneğine `"debug_level": 1` ekleyerek tek kare çalıştırıp C7x `Layer Cycles` tablosunu okumalıdır; tek bir vektörize olmayan operatör (ör. `AvgPool 1×1`) toplam sürenin >%75'ini tüketebilir.

## 6. Çift-Çekirdek C7x+MMA (`core_number=1` & `2`), Heterojen A53 Eş-Yürütme ve Derleyici Sınırları (`o1-11`)

- **Çift C7x+MMA çalıştırma (`C7x_1 + C7x_2`):** `edgeai-tidl-tools 11_00_06_00`'da derleme zamanı `inference_mode=1, num_cores=2` ayarı `batch=1` için desteklenmez. Ancak çalışma zamanında mevcut tek-çekirdek `artifacts/int8` ile iki bağımsız ONNX Runtime oturumunu `"core_number": 1` ve `"core_number": 2` seçenekleriyle açıp çekirdek başına ayrı iş parçacığı atamak (`src/model.py::CiftCekirdekGemDenetim`) gerçek `o1-11` kartında sorunsuz çalışır (`DDR_SHARED_MEM: 14 allocs / 14 frees`) ve akış hızını **`13,24 FPS → 22,62 FPS`** (+%70,8, `~2,34 TOPS` etkin NPU kullanımı) seviyesine çıkarır.
- **Heterojen NPU+CPU gecikme gizleme:** `TIDLExecutionProvider` C7x+MMA üzerinde çalışırken Python GIL serbest kaldığı için, 71 ms'lik NPU süresinin arkasına ARM Cortex-A53'te `11,2 ms` süren bit-eşdeğer LUT tabanlı CIE-Lab renk sapması kolu (`ThreadPoolExecutor`) gömüldü; `2×C7x` hattında sıfır FPS kaybıyla (`22,53` vs `22,62 FPS`) görüntü AUROC `0,9926 → 1,0000` ve F1 `0,959 → 0,994` oldu.
- **TIDL `11_00_06_00` derleyici sınırları (topluluk uyarısı):**
  - Çift boyutlu `2×2` depthwise konvolüsyon C7x'e aktarılmayıp CPU'ya düşer (grafiği çoklu alt grafiğe böler); `AveragePool 2×2` korunmalıdır.
  - `output_feature_16bit_names_list` ile son düğümleri karma 16-bit yapmak `11_00_06_00` derleyicisinde kalibrasyon bitiminde `SIGSEGV (-11)` üretir; AM67A üzerinde tam `INT8` tek kararlı seçenektir.
