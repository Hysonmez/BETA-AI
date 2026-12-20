# Süzme hangi durumda işe yarıyor?

**Karar.** Ana değerlendirme ham ağla yapılıyor. Ağ sabit girişimde bazı ek çiftleri bulabiliyor. Bununla birlikte süzme, çift eklenmeden önce de pozitif üretebiliyor. Aşağıdaki sayılar tek bir kartta iki ayrı test oturumuna ait. Arama merkezi 16 Hz, eklenen çiftin genlik katsayısı 2 mg.

| Girişim | Ortak negatif | Ham → süzülmüş geri bulma | Darbesiz + / 120 | Darbeli + / 120 | Maliyet |
|---|---:|---:|---:|---:|---:|
| Ek ton yok | 118 | 68 → 68 | 2 → 2 | 69 → 69 | 61 → 61 |
| 16 Hz, 3 mg | 107 | 0 → 55 | 0 → 13 | 2 → 63 | 118 → 122 |
| 16,7 Hz, 3 mg | 119 | 9 → 9 | 1 → 1 | 9 → 9 | 116 → 116 |
| 16 → 16,7 Hz, 3 mg | 119 | 4 → 4 | 1 → 1 | 5 → 5 | 120 → 120 |
| 24 Hz, 5 mg | 118 | 68 → 68 | 2 → 2 | 69 → 69 | 61 → 61 |

Geri bulma sayısının paydası iki yolun da darbe öncesinde negatif dediği pencerelerdir. Maliyet bütün eşlerde bir yanlış alarmı beş kaçırma değerinde sayar. Aynı kontrol penceresi farklı genliklerde tekrar kullanılır. Satırlar birbirine eklenmez.

**Sabit girişim.** Süzme tüm 120 çiftte 61 ek pozitif ve 13 ek darbesiz pozitif üretti. Bir yanlış alarmın maliyeti 61 / 13 ≈ 4,69 kaçırmayı aştığında kazanım kaybolur. Beş kat ağırlıkta toplam maliyet dört birim arttı.

**Frekans kayması.** İki saniyelik 16 → 16,7 Hz taramada sabit frekanstaki faz tutarlılığının ortalaması 0,395’e düştü. 0,90 koşulu ve genlik eşiği birlikte hiçbir darbesiz pencerede sağlanmadı. Süzgeç devreye girmeyince iki yol da aynı sonucu verdi.

## Zayıf hedefler dahil tüm genlikler

Kayan girişimde 16 Hz arama için ölçülen sonuçlar aşağıdadır. Tüm merkezler, üç yöntem ve tüm girişimler [300 satırlık CSV dosyasındadır](olcum/harita.csv).

| Katsayı (mg) | Ortak negatif | Ham → süzülmüş geri bulma | Darbesiz + / 120 | Maliyet |
|---|---:|---:|---:|---:|
| 0,5 | 119 | 1 → 1 | 1 → 1 | 123 → 123 |
| 1 | 119 | 3 → 3 | 1 → 1 | 121 → 121 |
| 2 | 119 | 4 → 4 | 1 → 1 | 120 → 120 |
| 4 | 119 | 23 → 23 | 1 → 1 | 101 → 101 |
| 8 | 119 | 81 → 81 | 1 → 1 | 43 → 43 |

## Ayrı doğrulamalar ve kapsam

İlk test kilitlendikten sonra iki ayrı 120 saniyelik doğrulama oturumu kullanıldı. Aşağıdaki sonuçlar ana test skoruna eklenmedi. Burada sunulan çalıştırılabilir sürüm ilk kilitli ağ ve sabit süzgeci içerir.

- **D2.** Kaymayı izleyen yöntem 16 Hz ve 2 mg koşulunda ortak negatiflerde geri bulmayı 0/56’dan 31/56’ya çıkardı. Aynı koşulda darbesiz pozitifler 1/60’tan 4/60’a çıktı. Genel yanlış pozitif oranı %6,25 ile %5 sınırını aştı. Maliyet 181’den 198’e çıktı. Yedi koşulun dördü geçti.
- **D3.** Sürekli tonlarla desteklenen farklı bir ağ ve seçici süzgeç denendi. Aynı yeni ağın ham ve seçici yollarında kaymada geri bulma 27/53’ten 32/53’e yükseldi. İki yolda da ekleme öncesinde 1/60 pozitif vardı. Genel Macro-F1 0,7206’dan 0,7193’e inerken maliyet 142’den 151’e çıktı. On koşulun yedisi geçti. Yeni kör test başlatılmadı.

D2’de ortak negatifler üç, D3’te dört işlem yoluna göre belirlendi. Paydalar ve zeminler farklı olduğu için oturumların oranları doğrudan karşılaştırılamaz.

**Sınırlar.** Zaman ve frekans aralığı önceden tanımlı sayısal çiftler kullanıldı. Eğitim, doğrulama ve test aynı kartta farklı zamanlarda yapıldı. Başka kartlarda, farklı günlerde veya fiziksel makine arızalarında başarı gösterilmedi. IMU’nun fiziksel algılama sınırı ölçülmedi.
