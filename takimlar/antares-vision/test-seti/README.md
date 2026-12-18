# test-seti/

Jüri Heyeti'nin modeli test etmesi için test verisi (şartname md. 5).

## Bu klasördeki veri

50 gerçek İHA görüntüsü, 196 insan, tek sınıf `human` (YOLO biçimi). 40 görüntüde insan var, 10 görüntü insansız.
Görüntülerin hiçbiri eğitimde, doğrulamada ya da TIDL kalibrasyonunda kullanılmadı.

| Kaynak | Görüntü | Açıklama |
|---|---|---|
| HERIDAL (IPSAR, FESB, Split Üniversitesi) | 36 | 29 insanlı (hiç kullanılmamış test bölümü), 7 insansız 2688×1512 kırpma |
| WiSARD (Autonomous Flight Systems Lab, University of Washington) | 14 | tepeden çekilmiş uçuşlardan 11 insanlı (yeniden etiketlendi), 3 insansız |

- Sis **sentetiktir** (Koschmieder modeli): 10 temiz, 11 hafif, 11 orta, 8 yoğun insanlı görüntü; insansızlarda
  da farklı düzeyler. Gerçek sisli görüntü yoktur.
- WiSARD karelerinde seçilebilen yüzler bulanıklaştırıldı.
- Ağaç altında ya da eğik açıyla çekilmiş WiSARD uçuşları alınmadı; küme bu yönüyle kolaylaştırılmıştır.

Atıf:
- D. Božić-Štulić, Ž. Marušić, S. Gotovac, "Deep Learning Approach in Aerial Imagery for Supporting Land Search and
  Rescue Missions", IJCV, 2019 (HERIDAL).
- D. Broyles, C. Hayner, K. Leung, "WiSARD: A Labeled Visual and Thermal Image Dataset for Wilderness Search and
  Rescue", IROS, 2022.

Lisanslar ve yapılan değişiklikler:

- **HERIDAL:** CC BY 3.0 Unported (http://ipsar.fesb.unist.hr/HERIDAL%20database.html). Değişiklikler: sentetik sis;
  insansız kareler 2688×1512 olarak kırpıldı.
- **WiSARD:** MIT. Değişiklikler: sentetik sis, yüz bulanıklaştırma, insan kutuları yeniden etiketlendi.

```text
MIT License

Copyright (c) 2022 Daniel Broyles, Christopher Hayner, Karen Leung

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
