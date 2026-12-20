# training/

Bu klasörde teslim modellerini üreten eğitim, nicemleme ve TIDL dönüşüm betikleri var. Betikleri kartta değil, PC'de çalıştırdım (x86, PyTorch ve GPU; TIDL derlemesi için TI edgeai-tidl-tools 11_00). Hangi dosyanın hangi adımda kullanıldığı ve hangi modeli ürettiği `ICERIK.txt` içinde. Eğitim ortamı, süre, veri ve derleme ayarları ana README'nin "Model" bölümünde.

Alt klasörler: `egitim/` eğitim, `donusum/` ONNX aktarımı, nicemleme ve TIDL derlemesi, `degerlendir/` test seti ve doğrulama kümesinin seçimi, `pc/` PC'deki derleme, paketleme ve emülatörle karşılaştırma betikleri, `tidl_denemeler/` teslim modeline girmeyen derleme denemeleri. Eğitim verisi (VisA) bu klasörde yok; `egitim/visa_indir.sh` ile indirilir.
