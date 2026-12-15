# test-seti/

Jüri Heyeti'nin modeli test etmesi için gereken test verisini bu klasöre koyun (şartname md. 5). Görev türünüze uyan biçim için [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats) sayfasına bakın; bu klasör, oradaki `test-seti/` kök klasörüne karşılık gelir.

- Eğitimde kullandığınız veriyi buraya koymayın. Demo videosunda, test verisinin modelin başarımında avantaj yaratmadığı gösterilmelidir (şartname md. 5).
- Test verisi kişisel veri ya da kişiyi tanımlayabilecek bilgi içermemelidir (şartname md. 8).

## GemDenetim test seti

- **Kaynak:** [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), `carpet` kategorisinin **resmî test kısmının tamamı**: 28 sağlam + 89 kusurlu = 117 görüntü (kusur türleri: renk, kesik, delik, metal kirlenme, iplik).
- **Biçim:** sınıflandırma (`siniflar.txt` + `goruntuler/saglam`, `goruntuler/kusurlu`). Özgün 1024×1024 PNG'ler 512×512 JPG'ye küçültüldü (`training/mvtec_hazirla.py`). Her dosyanın özgün adı ve kusur türü `veri/bolme.csv` içindedir.
- **Eğitimle ayrım:** model yalnızca MVTec'in resmî *eğitim* kısmındaki sağlam görüntülerle eğitildi; bu klasördeki hiçbir görüntü eğitimde ya da doğrulamada kullanılmadı (betik kesişimi denetler).
- **Lisans:** Bu klasördeki görüntüler repodaki MIT lisansına **tabi değildir**. MVTec AD, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) lisansıyla yayımlanmıştır: yalnızca ticari olmayan kullanım, atıf ve aynı lisansla paylaşım. Atıf: P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection", CVPR 2019.
