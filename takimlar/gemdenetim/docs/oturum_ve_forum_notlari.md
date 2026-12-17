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
