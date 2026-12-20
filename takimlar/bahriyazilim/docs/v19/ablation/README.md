# V1.9 bileşenlerinin önerilere etkisi

**En belirgin katkı 100 Hz jiroskop yolundan geldi.** Ham örneklerin bulunduğu 6.093 istekte bu yolu açınca 464 doğru öneri kazanıldı, 169 doğru öneri kaybedildi. Sistem 25 hatayı önledi ve 19 yeni hata yaptı. Kalan 6.403 istekte bu yol kullanılmadığı için etkisi yoktu. H2OmniX 01–05’teki tek doğru öneri de ham örneklerle geldi. Tek olay farklı teknelere uyumu kanıtlamaz.

## Aynı hedefte karşılaştırma

Her satır bir yöntemin kendi sonucunu gösterir. Artı ve eksi sütunları, o satırdan **tam V1.9’a geçince** hangi önerilerin değiştiğini sayar. Örneğin V1.8’e karşı net 66 doğru öneri kazanıldı ve hata sayısı 20 azaldı.

| Yöntem | Doğru | Hatalı | Kararı değişen | Doğru + / − | Hata önlenen / eklenen | Karışım MAE, °/s |
|---|---:|---:|---:|---:|---:|---:|
| Tam V1.9 | 6.411 | 40 | 0 | 0 / 0 | 0 / 0 | 0,67769 |
| V1.8 | 6.345 | 60 | 616 | 315 / 249 | 36 / 16 | — |
| Sabit belirsizlik çarpanı, `static` | 6.422 | 43 | 34 | 10 / 21 | 3 / 0 | 0,67769 |
| Risk ve öğrenilen hata payı kapalı, `no_risk` | 6.439 | 41 | 37 | 4 / 32 | 1 / 0 | 0,67769 |
| Karışımda yalnız Wave, `no_mix` | 6.412 | 39 | 10 | 4 / 5 | 0 / 1 | 0,66878 |
| Salınım ağırlığı sıfır, `no_physics` | 6.412 | 39 | 10 | 4 / 5 | 0 / 1 | 0,67990 |
| Yalnız 10 Hz bloklar, `blocks` | 6.116 | 46 | 677 | 464 / 169 | 25 / 19 | 0,67769 |
| Ham veri varsa daha sıkı onay, `strict_hf` | 5.460 | 16 | 975 | 951 / 0 | 0 / 24 | 0,67769 |

**Karışımın katkısı sınırlı.** Salınım ağırlığı eklenince karışımın ortalama mutlak hatası 0,00221 °/s azaldı. Yalnız Wave tahmini toplamda daha düşük hata verdi. İki satırın karar sayıları eşit olsa da değişen on önerinin dokuzu ortak. `no_physics` yalnız karışım ağırlığını sıfırlar. Salınım öznitelikleri risk ve ağırlık hesaplarına girmeye devam eder. `static` yalnız V1.9 belirsizlik çarpanını sabitler. `no_risk` hem risk denetimini hem öğrenilen hata payını değiştirir. Ham veride `strict_hf` yalnız yüksek frekanslı modelin en az %98 olasılık ve en çok 1,50 °/s üst sınır koşullarını sağlayan önerilerini kabul eder. Bu etkiler birbirine eklenemez.

**Ölçüm.** Her yöntem aynı 10 gruptaki 37 kayıt bölümünü bağımsız olarak baştan oynattı. 12.496 isteğin tümünde kayıt anahtarı, sıra, seçilen adım, gerçek değer ve bekleme süresi eşleşti. Hedef ve süre sınırları sırasıyla 1,50 °/s ile 900 ms. Geç öneri yoktu. Seafar’da V1.8 ile tam V1.9 aynı 2.852 kararı verdi. Sabit çarpan kullanıldığında tek bir doğru öneri kayboldu. Bu, önceki test verileriyle yerel CPU üzerinde yapılan tanı çalışmasıdır. Kart hızını veya yeni bir seyirde başarıyı ölçmez.

[Grup sonuçlarında](paired.csv) `mix_mae` çekimser kararlar dahil tüm seçilen hedeflerdeki 10 Hz karışım hatasıdır. `mae` her kararın bildirdiği tahminin hatasıdır. Bu ikinci ölçüm V1.8’de 0,74714 ve tam V1.9’da 0,66657 °/s çıktı. `raw` ve `coarse` satırları on grubun aynı isteklerini ham veri mevcudiyetine göre yeniden ayırır. [Denetim kaydı](audit.json) kilitleri ve zaman ölçümleri hariç eşleşmiş kararların özetlerini içerir.

## Tekrar çalıştırma

Takım klasöründe önce kısa H2OmniX sınamasını, sonra tüm grupları ayrı boş dizinlerde çalıştırabilirsiniz. Çıktılar her dizinin `report` klasörüne yazılır.

```sh
python -m unittest tests.test_ablate19 -v
python -m training.ablate19 run/ablation-smoke --groups prior --workers 2
python -m training.ablate19 run/ablation-all --workers 3
```
