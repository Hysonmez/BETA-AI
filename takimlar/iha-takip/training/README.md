# training/

Eğitim, dışa aktarma, derleme ve veri hazırlama betikleri. Sıra:

| Adım | Betik | Ortam |
|---|---|---|
| 1. Test seti (12 video, sabit kural) | `test_seti_hazirla.py` | bilgisayar |
| 2. Dedektör eğitimi, YOLOX-s-lite 640 | `egit_win.py` + `yolox_s_lite_iha.py` (+ `mmcv_ops_yedek.py`) | Windows, GPU (torch 2.11 + CUDA 12.8, mmengine 0.10.7, mmcv-lite 2.2.0, TI edgeai-mmdetection r11) |
| 3. ONNX + prototxt ve TIDL derlemesi | `disa_aktar_derle.sh` → `disa_aktar_s.py` (Focus → eşdeğer 6x6 evrişim) → `derle.py` | WSL Ubuntu 22.04: TI eğitim ortamı (torch 2.4) + edgeai-tidl-tools 11_00_06_00 |
| 4. Seçici verisi: kart hattının kendi koduyla adaylar | `secici_veri.py` | bilgisayar (onnxruntime) |
| 5. Eşik ayarı: 102 ayar videosunda geri beslemeli hat | `hat_ayar.py` (+ `secici_egit.py --dislanan ayar`) | bilgisayar |
| 6. Son seçici ve numpy'a aktarım (R=0,10, KUTU_EN_AZ=0,20) | `secici_egit.py --R 0.10 --kutu-en-az 0.20` → `secici_disa_aktar.py` | bilgisayar (scikit-learn) |
| Hedef boyutuna göre başarım | `boy_analizi.py` | bilgisayar |
| Şema | `sema_ciz.py` | bilgisayar |

Notlar:
- Dedektörün eğitim verisi UAV-Anti-UAV Train bölümünden 320×320 parçalardır (COCO biçiminde
  `train.json` / `val.json`, tek sınıf `iha`). Doğrulama parçaları eğitimdekinden farklı videolardan gelir.
- TI'ın eğitim ortamı torch 2.4'e sabittir; o sürümde RTX 50 serisi (Blackwell) için çekirdek yoktur.
  GPU eğitimi bu yüzden Windows'taki torch 2.11 ortamında, aynı TI kaynak ağacı ve aynı yapılandırmayla
  yapıldı. Derlenmiş mmcv işlemleri yerine `mmcv_ops_yedek.py` kullanılır (YOLOX eğitimi yalnız NMS'e
  ihtiyaç duyar; o da torchvision ile gerçeklenir).
- `yolox_tiny_lite_iha.py` + `egit.sh`: ilk denenen küçük model (YOLOX-tiny-lite 416, CPU eğitimi);
  karşılaştırma için tutuldu.
- `gpu_ortam_kur.sh` + `egit_gpu.sh` + `iha_yamalar.py`: aynı eğitimin WSL'de GPU ile yapılması için
  hazırlanan yol. Disk yetmediği için kurulum tamamlanmadı; bu yol denenmedi.
- `takipci_derle.py`: takipçiyi (VitTrack) TIDL'e derleme denemesi. 203 düğümün 201'i derlendi, ancak kartta
  oturum açılırken süreç çöktüğü için kullanılmadı; takipçi A53'te çalışır.
- `egitim_s_dogrulama.csv`: dedektör eğitiminde turlara göre doğrulama sonuçları.
