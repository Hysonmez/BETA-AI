# test-seti/

UAV-Anti-UAV veri setinin (arXiv 2512.07385) Test bölümünden 12 havadan havaya İHA videosu. Her
videonun ilk 900 karesi kullanılır; toplam 5.501 kare.

- `girdi/<ad>.mp4`: video. Kareler kaynaktakiyle bit bit aynıdır; uzun videolar yeniden kodlanmadan
  kesildi (`ffmpeg -c copy`).
- `hedef/<ad>.txt`: her satır bir kare: `x,y,genişlik,yükseklik,görünür` (piksel; görünür 1/0).
  Hedef ilk karede takipçiye verilir; başarım yalnız hedefin görünür olduğu karelerde ölçülür.
- `liste.csv`: videoların kaynağı, kare sayısı, çözünürlüğü, görünür kare sayısı ve hedefin ortanca boyu.

Seçim kuralı sonuca bakılmadan sabitlendi (`training/test_seti_hazirla.py`): Test bölümünün 420 videosu
ad sırasına dizilir, 20261220 tohumuyla karıştırılır ve hedefin ilk karede görünür ve en az 4×4 px
olduğu ilk 12 video alınır.

Eğitimde kullanılmadı: dedektör yalnız Train bölümünden, seçici yalnız bu 12 video dışındaki Test
videolarından öğrendi. Görüntüler havadan çekilmiş gökyüzü, arazi ve yerleşim alanlarıdır. Her
videodan iki kare gözle denetlendi; tanınabilir bir kişi görülmedi.
