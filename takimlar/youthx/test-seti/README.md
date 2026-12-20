# Sentetik doğrulama seti

48 gri görüntü, 24 temiz ve 24 kusurlu. `training/train_baseline.py` tarafından eğitim kümesinden farklı tohumlarla üretilmiştir. Klasör adı görüntünün ikili etiketidir. `sentetik-demo.json` değerlendirmeyi sentetik olarak işaretler.

Gerçek yarışma test setindeki fiziksel numuneleri eğitim ve kalibrasyondan ayrı tutun. PGM dosyaları doğrudan okunur. PNG/JPEG ile değerlendirme yapılacaksa Pillow'u değerlendirme ortamına ekleyin.
