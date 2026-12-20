# Kayıtlı VLA örnekleri

masked_v2_board_replay.npz dosyası 10 senaryo için 190 dizi içerir. Senaryo adları model/EXPORT_REPORT.json içindeki board_cases listesinden alınır. Her senaryo için 13 girdi ve 6 referans çıktı bulunur.

- `{senaryo}__in__{ad}` yapısındaki diziler modele verilir.
- `{senaryo}__out__{ad}` yapısındaki diziler yalnızca karşılaştırmada kullanılır.

Kayıtlar dışa aktarım sırasında hazırlanmıştır. Bazı senaryolar aynı girdinin varyasyonlarıdır. Eğitimden bağımsızlık ve saha başarımı bu karşılaştırmayla gösterilemez.
