# İlk karar: DEVAM — 19 Aralık 2026, 12:30 TSİ

**+30 saniye.** 142.764 eğitim, 1.919 örtüşmeyen doğrulama penceresi. Her çift
**MAE / P95 mutlak hata**, birim bağıl nem yüzde puanı. Sıra: toplam;
30 Aralık (960); 31 Aralık (959); yüksek değişim (234).

- Son ölçüm: 0,6301 / 2,0148; 0,6336 / 2,1443; 0,6265 / 1,9672; 2,2246 / 3,9476.
- Son 10 ortalaması: 0,7140 / 2,2265; 0,7161 / 2,3990; 0,7119 / 2,1768; 2,5271 / 4,5260.
- Doğrusal trend: 0,5442 / 1,8223; 0,5640 / 1,8508; 0,5245 / 1,7747; 1,3114 / 3,7637.
- Ridge: 0,3571 / 0,9985; 0,3728 / 1,0762; 0,3414 / 0,9566; 0,8196 / 2,7007.
- **Artırmalı ağaçlar:** 0,2655 / 0,9689; 0,2708 / 0,9599; 0,2602 / 0,9751; 0,7795 / 2,6715.

En iyi basit her iki gün de trend. Kazanç 0,2932 (%51,98) ve 0,2642 (%50,38);
toplam **0,2787 (%51,21)**. Takımın %10 ve iki günde üstünlük hedefi karşılandı.
P95 azaldı; 31 Aralık'ta ridge P95'i biraz daha düşük. Eğitimde sabitlenen
|ΔRH| ≥ 1,300074 alt grubunda kazanç 0,5319 (%40,56), fakat hatalar daha büyük.
Düz kesimler ana ölçümde. Eksik pencere yok. Ağaçların hafif aktarım farkı 0,
9 birim testi geçti. Bu karar sırasında 1–2 Ocak sensörleri açılmadı.

[Pieters vd., CC BY 4.0](../training/README.md): yetiştirme odası, [SHT35](https://pmc.ncbi.nlm.nih.gov/articles/PMC7309107/).
Eğitim CSV'sinde ardışık farklı RH değerleri arasında gözlenen en küçük adım
yaklaşık 0,00152. [HDC2010](https://www.ti.com/document-viewer/HDC2010/datasheet/GUID-XXXXXXXX-SF0T-XXXX-XXXX-000000227336)
14 bitte yaklaşık 0,0061 puanlık nominal adıma, tipik ±0,1 puan tekrarlanabilirliğe
ve belirtilen koşullarda tipik ±2 puan doğruluğa sahip. Kazanç sayısal adımdan
büyük, mutlak doğruluk ölçeğinden küçük. Aynı sensörün gelecekteki okumasını
öngörmek, gerçek havanın nemini bu doğrulukta bildiğimizi göstermez.

**DOĞRULANMADI:** kartta okuma, 1 Hz kararlılığı, sera performansı, forum üyeliği
ve KYS başlığı. Tekrar: `py -B takimlar/team1010/egit.py` ve
`py -B -m unittest discover -s takimlar/team1010`. Sonraki aşama: 1–30 s ve
29 Aralık aralık kalibrasyonu. Bu belge ilk karar anını kaydeder.
