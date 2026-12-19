# src/

Kartta çalışan uygulama ve çıkarım kodu. Çıkarımın tamamı T3-GEM-O1 üzerinde yapılır; PyTorch gerekmez,
internet bağlantısı kullanılmaz. Çalıştırma komutları ana [README](../README.md) içinde.

| Dosya | Görevi |
|---|---|
| `pipeline.py` | Uçtan uca uygulama: görüntü, klasör, video, akış ya da kamera → sis analizi → karolu tespit → ekran/dosya çıktısı |
| `canli.py` | Kartta canlı tespit (drone ya da telefon akışı, kamera): tarayıcıdan izlenir, işlenen her kare `cikti/kayit/` içine yazılır |
| `tespit.py` | ONNX modeliyle karolu tespit ve kopya kutu ayıklama; TIDL derleme çıktısı varsa hızlandırıcı, yoksa CPU |
| `analiz.py` | Karenin sisli olup olmadığını ve sis yoğunluğunu ölçer |
| `iyilestirme.py` | Fast DCP ile sis giderme |
| `degerlendir.py` | `test-seti/` üzerinde mAP@0.5, precision, recall, FPS ve gecikme; `sonuc.json` ve karşılaştırma görüntüleri |
