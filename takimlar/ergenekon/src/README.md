# src/

Kartta (T3 Gemstone O1) çalışan kod. Yalnızca NumPy, OpenCV ve ONNX Runtime (TIDLExecutionProvider) kullanır; PyTorch ya da Ultralytics gerekmez. Kurulumdan sonra internet bağlantısı gerekmez.

| Dosya | Görevi |
|---|---|
| `arac_tipi.py` | Model oturumu (TIDL hızlandırıcısı ya da `--cpu` ile yalnız CPU), letterbox ön işleme, DFL + kutu çözme + NMS son işleme (Ultralytics ile birebir aynı sonuç) |
| `metrik.py` | mAP@0.5 ve mAP@0.5:0.95 hesabı (Ultralytics doğrulamasıyla aynı yöntem: 101 noktalı AP, IoU 0,5–0,95) |
| `degerlendir.py` | `test-seti/` üzerinde değerlendirme; ısınma sonrası süre ölçümü, `sonuc.json` ve `tahminler.json` (`degerlendir.sh` çağırır) |
| `canli.py` | Kameradan ya da akıştan canlı tespit, araç takibi ve tip sayımı; tarayıcıya izleme akışı (`:8080`) ve `olaylar.jsonl` sayım kaydı |

Kartta çalıştırma için ana README'deki "Kurulum ve çalıştırma" başlığına bakın (`sudo su` ve `source /opt/t3-edgeai-env` gerekir).
