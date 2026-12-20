# Geçmiş hareketi izleyerek yöntem değiştirmek

85 km'lik kayıtta yeni ağ, eski yöntemin gerisinde kaldı. Aynı tekne için hangi yöntemin daha iyi işlediğini son 40 tamamlanmış istekte izleyen bir seçici denedik. Üç yöntem adına da sürekli IMU kaydı gerekir. Başlangıçta V1.7 kullanılır. Her istek gelmeden yöntem kesinleşir. Sonraki ölçümler yalnız sonraki istekler için kullanılabilir.

[Önceden yazılmış deney kuralları](plan.md) · [Dokuz grubun dökümü](summary.json) · [Kod](../../../training/shadow17.py) · [Nedensellik sınamaları](../../../tests/test_shadow17.py)

| Grup | Hareket azalması V1.7 → seçici | Zamanında doğru | Yanlış |
|---|---:|---:|---:|
| 85 km | %6,31 → %11,02 | 17 → 19 | 1 → 1 |
| Ana kıyas | %14,64 → %14,33 | 2.210 → 2.159 | 27 → 30 |
| Dört CANOE kesiti | %13,68 → %13,31 | 486 → 481 | 13 → 13 |
| Yeni CANOE sonları | %11,21 → %11,21 | 44 → 44 | 5 → 5 |
| H2OmniX 01–05 | %14,27 → %11,66 | 0 → 0 | 0 → 0 |

85 km'deki 1.910 isteğin 1.285'inde sekiz bekleme adımına sınırlandırılmış eski ağ seçildi. Bu, teknenin adını girdi olarak almadığımız halde önceki gözlemlerden yöntem tercihi öğrenilebildiğini gösteriyor. Aynı kural ana grupta 51 isabet kaybedip üç ek hata yaptı. 561 yeni CANOE isteğinin tümünde V1.7 kaldı. Bu nedenle ana karar yoluna eklemiyoruz.

Mac'teki tekrar O1'den alınmış V1.6 ve V1.7 kararlarıyla yerelde yeniden hesaplanmış, sekiz adımla sınırlı V1.4 kararlarını kullandı. Bu varyantın bütçesi tarihsel V1.4'ten farklı. Algoritma gözlenen sonuçlar üzerine tasarlandı. Bağımsız başarı ve üçlü sistemin kart gecikmesi hakkında çıkarım yapmıyoruz. Takım dizininde `python3 -B -m training.shadow17` kayıtlı sonuçları yeniden denetler.
